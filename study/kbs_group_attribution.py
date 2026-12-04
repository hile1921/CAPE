"""Measure fixed-target input-group attributions for two independent natural rollouts."""

import argparse
from contextlib import closing
import gc
import json
from math import factorial, sqrt
from pathlib import Path
import sqlite3

from prepare_kbs_proofwriter import closure, encode, sentence
from run_kbs_proofwriter import FINAL, FINAL_PREFIX, MODELS, Runner, cached_model, sha256, subset_for_ea


PROTOCOL = "20261128-proofwriter-group-attribution-v1"
GROUPS = ("supporting_facts", "other_facts", "supporting_rules", "other_rules")
FULL = (1 << len(GROUPS)) - 1
MODELS_WITH_CHECKPOINTS = tuple(model for model in MODELS if not model.startswith("llama/"))


def proof_leaves(atom, known):
    depth, _, body = known[atom]
    if not depth:
        return {atom}
    return set().union(*(proof_leaves(premise, known) for premise in body))


def masked_prompts(task):
    facts = {tuple(atom) for atom in task["facts"]}
    rules = [(tag, tuple(map(tuple, body)), tuple(head)) for tag, body, head in task["ground_rules"]]
    known = closure(facts, rules)
    conclusion = tuple(task["choices"][task["reference"]])
    supporting_facts = {sentence(atom).casefold().strip(" .") for atom in proof_leaves(conclusion, known)}
    supporting_rules = {rule for rule, _ in task["clean_proof"]}

    introduction, statements = task["prompt"].split("\n\nFacts\n", 1)
    facts_text, rest = statements.split("\n\nRules\n", 1)
    rules_text, question = rest.split("\n\nWhich statement follows?", 1)
    fact_ids = [0 if row.split(": ", 1)[1].casefold().strip(" .") in supporting_facts else 1
                for row in facts_text.splitlines()]
    rule_ids = [2 if row.split(": ", 1)[0] in supporting_rules else 3 for row in rules_text.splitlines()]
    if fact_ids.count(0) != len(supporting_facts) or rule_ids.count(2) != len(supporting_rules):
        raise ValueError(f"Cannot align the labelled facts and rules with the reference proof: {task['id']}")

    def filtered(text, groups, mask):
        return "\n".join(row for row, group in zip(text.splitlines(), groups, strict=True) if mask & (1 << group))

    prompts = [introduction + "\n\nFacts\n" + filtered(facts_text, fact_ids, mask)
               + "\n\nRules\n" + filtered(rules_text, rule_ids, mask) + "\n\nWhich statement follows?" + question
               for mask in range(FULL + 1)]
    if prompts[FULL] != task["prompt"]:
        raise ValueError("The full coalition must match the unmodified model prompt")
    return prompts, [fact_ids.count(i) + rule_ids.count(i) for i in range(len(GROUPS))]


def exact_shapley(values):
    length = len(GROUPS)
    output = []
    for i in range(length):
        bit = 1 << i
        contributions = 0.0
        for mask in range(FULL + 1):
            if mask & bit:
                continue
            size = mask.bit_count()
            weight = factorial(size) * factorial(length - size - 1) / factorial(length)
            contributions += weight * (values[mask | bit] - values[mask])
        output.append(contributions)
    if abs(sum(output) - values[FULL] + values[0]) > 1e-8:
        raise ArithmeticError("Shapley values did not sum to the full-minus-empty score")
    return output


def cosine(first, second):
    norm = sqrt(sum(x * x for x in first) * sum(y * y for y in second))
    return sum(x * y for x, y in zip(first, second, strict=True)) / norm if norm > 1e-12 else None


def observed_target(answer, output):
    finals = list(FINAL.finditer(output))
    if not answer or not finals:
        return None
    reasoning = output[:finals[-1].start()].strip()
    if len(reasoning.split()) < 3:
        return None
    return " " + answer, reasoning


class TargetScore:
    def __init__(self, runner):
        self.runner = runner
        self.torch = runner.torch

    def score(self, prompts, target, reference=False):
        torch = self.torch
        tokenizer = self.runner.tokenizer
        model = self.runner.model
        goal = tokenizer(target, add_special_tokens=False).input_ids
        if not goal:
            raise ValueError("Cannot score an empty target")
        rows = [torch.tensor([*prompt, *goal]) for prompt in prompts]
        lengths = torch.tensor([len(row) for row in rows], device="cuda:0")
        padded = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True,
                                                padding_value=tokenizer.pad_token_id).to("cuda:0")
        mask = (torch.arange(padded.size(1), device="cuda:0")[None, :] < lengths[:, None]).long()
        pos = lengths[:, None] - len(goal) - 1 + torch.arange(len(goal), device="cuda:0")[None, :]
        batch = torch.arange(len(rows), device="cuda:0")[:, None]
        token_ids = torch.tensor(goal, device="cuda:0").repeat(len(rows))
        with torch.inference_mode():
            if reference:
                full = model(input_ids=padded, attention_mask=mask, use_cache=False).logits
                logits = full[batch, pos].float().reshape(-1, full.size(-1))
                result = logits.gather(1, token_ids[:, None])[:, 0] - torch.logsumexp(logits, dim=1)
            else:
                hidden = model.base_model(input_ids=padded, attention_mask=mask, use_cache=False).last_hidden_state
                activations = hidden[batch, pos].flatten(0, 1)
                blocks = []
                offset = 0
                for block in activations.split(192):
                    logits = model.get_output_embeddings()(block).float()
                    tokens = token_ids[offset:offset + len(block)]
                    blocks.append(logits.gather(1, tokens[:, None])[:, 0] - torch.logsumexp(logits, dim=1))
                    offset += len(block)
                result = torch.cat(blocks)
        return result.reshape(len(rows), -1).mean(dim=1).cpu().tolist()


def explain(runner, scorer, prompts, target):
    answer, reasoning = target
    components = []
    for prefix, text in ((FINAL_PREFIX, answer), ("", reasoning)):
        contexts = [runner.render({"prompt": prompt}, prefix) for prompt in prompts]
        values = scorer.score(contexts, text)
        components.append({"scores": values, "shapley": exact_shapley(values)})
    a, r = components
    return {"answer": a, "reasoning": r, "similarity": cosine(a["shapley"], r["shapley"])}


def load_source(root, model, digest):
    file = root / (model.replace("/", "-") + ".sqlite")
    with closing(sqlite3.connect(file.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        manifest = json.loads(db.execute("SELECT json FROM manifest").fetchone()[0])
        if manifest["cases_sha256"] != digest or manifest["model"] != model:
            raise ValueError("Natural outputs and frozen task manifest do not match")
        return file, {(item, draw): (answer, completion)
                      for item, draw, answer, completion in db.execute(
            "SELECT item,draw,answer,completion FROM outputs WHERE arm='natural' AND mode='continue'")}


def run_model(name, tasks, panels, arguments, origin):
    version, revision = cached_model(name, origin)
    runner = Runner(version)
    scorer = TargetScore(runner)
    cases_sha = sha256(arguments.cases)
    source, natural = load_source(arguments.formal, name, cases_sha)
    expected = {(task["id"], draw) for task in tasks for draw in range(2)}
    if set(natural) != expected:
        raise ValueError(f"The fixed natural rollout panel is incomplete for {name}")
    probe = next((task for task in tasks if observed_target(*natural[(task["id"], 0)])), None)
    if probe is None:
        raise ValueError(f"No usable attribution calibration target for {name}")
    probe_context = [runner.render({"prompt": p}, "") for p in (panels[probe["id"]][0][FULL], panels[probe["id"]][0][0])]
    probe_target = observed_target(*natural[(probe["id"], 0)])[1]
    plain = scorer.score(probe_context, probe_target, True)
    fast = scorer.score(probe_context, probe_target)
    error = max(abs(a - b) for a, b in zip(plain, fast, strict=True))
    if error > 0.01:
        raise ValueError(f"Fixed-target scoring needs recalibration: {name} {error}")

    artifact = arguments.output / (name.replace("/", "-") + ".sqlite")
    info = {"protocol": PROTOCOL, "groups": GROUPS, "model": name, "revision": revision,
            "cases_sha256": cases_sha, "natural_outputs_sha256": sha256(source), "verification_error": error}
    with closing(sqlite3.connect(artifact)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS manifest (json TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS scores (item TEXT, draw INTEGER, record TEXT, PRIMARY KEY (item, draw))")
        recorded = db.execute("SELECT json FROM manifest").fetchone()
        if recorded and recorded[0] != encode(info):
            raise ValueError("Existing scores were calculated from a different manifest")
        if not recorded:
            db.execute("INSERT INTO manifest VALUES (?)", (encode(info),))
            db.commit()
        saved = set(db.execute("SELECT item,draw FROM scores"))
        status = 0
        for task in tasks:
            item = task["id"]
            prompts, group_sizes = panels[item]
            for draw in range(2):
                if (item, draw) in saved:
                    status += 1
                    continue
                target = observed_target(*natural[(item, draw)])
                record = {"status": "target_missing", "group_sizes": group_sizes}
                if target:
                    record.update(explain(runner, scorer, prompts, target))
                    record.update(status="ok" if record["similarity"] is not None else "undefined_cosine",
                                  answer_target=target[0], reasoning_target=target[1])
                db.execute("INSERT INTO scores VALUES (?,?,?)", (item, draw, encode(record)))
                db.commit()
                status += 1
                if status % 16 == 0:
                    print("ATTR_PROGRESS", name, status, "/", len(expected), flush=True)
        if set(db.execute("SELECT item,draw FROM scores")) != expected:
            raise ValueError("Attribution output is incomplete")
    print("ATTR_COMPLETE", name, len(expected), sha256(artifact), flush=True)
    torch = runner.torch
    del scorer, runner
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("formal", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=MODELS_WITH_CHECKPOINTS, action="append")
    parser.add_argument("--llama-origin", type=Path, default=Path("model_origin.json"))
    parser.add_argument("--memory-fraction", type=float)
    args = parser.parse_args()
    if args.memory_fraction:
        import torch
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device=0)
    args.output.mkdir(parents=True, exist_ok=True)
    study = json.loads(args.cases.read_text(encoding="utf-8"))
    tasks = subset_for_ea(study["tasks"])
    panels = {task["id"]: masked_prompts(task) for task in tasks}
    origin = json.loads(args.llama_origin.read_text(encoding="utf-8"))
    for name in args.model or MODELS_WITH_CHECKPOINTS:
        run_model(name, tasks, panels, args, origin)


if __name__ == "__main__":
    main()
