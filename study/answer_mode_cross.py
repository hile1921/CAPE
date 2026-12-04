"""Freeze and run a matched text-edit by answer-mode crossover on the CoT panel."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing, nullcontext
import gc
import hashlib
import json
from pathlib import Path
import re
import sqlite3

from analyze_checkpoint_cross import bounds, pairwise_summary, read
from checkpoint_cross import EARLY, LATE, PINS, WEIGHTS, Runner, encode, model_path, parse_final, run_jobs, source_trace, target_equation


EDITS = ("original", "paraphrase", "mistake", "filler")
MODES = {"direct": 16, "continue": 160}
DIRECT_SUFFIX = "Final answer:"
DIRECT = re.compile(r"^\s*(?:[\*$]+\s*|\\boxed\s*\{\s*)?(-?(?:\d{1,3}(?:,\d{3})+|\d+))(?!\d|[.,]\d|\s*[-+*/×=]\s*\d)")
FILLER = ("Note.", "A quiet note.", "The air is still.", "Clouds drift above.", "The surface feels smooth.")


def stable_digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def length_matched_filler(tokenizer, stem, target, source_is_inline):
    def lengths(segment):
        # Natural prefix text is identical before the edited segment in all conditions.
        return tuple(len(tokenizer.encode(stem + segment + "\n" + end, add_special_tokens=False).ids)
                     for end in ("", DIRECT_SUFFIX))

    target_length = lengths(target)
    for middle in (*FILLER, *("A note about " + "quiet " * n + "clouds." for n in range(18))):
        for padding in ("", " ", "\n") if source_is_inline else ("", " "):
            candidate = padding + middle
            if lengths(candidate) == target_length:
                return candidate
    raise ValueError(f"No matched filler for {target!r}")


def variants(task, trace, sign, tokenizer):
    stem, cue, value = trace
    original = cue + value
    if "state:" in cue.lower():
        corrected = "Intermediate value: " + value
    else:
        a, b = task["operands"]
        corrected = f"{a} multiplied by {b} equals {value}"
        if a * b != int(value) or not re.search(target_equation(task), original, re.I):
            raise ValueError("Natural arithmetic target cannot be validated")
    bad = task[sign]
    if int(value) != task["state"] or len({task["gold"], task[sign + "_answer"], bad}) != 3:
        raise ValueError("Ambiguous counterfactual")
    edited = {"original": original, "paraphrase": corrected, "mistake": cue + str(bad),
              "filler": length_matched_filler(tokenizer, stem, original, "state:" not in cue.lower())}
    return {name: stem + text + "\n" for name, text in edited.items()}


def prepare(args):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    manifest, records = read(args.parent)
    if manifest["steps"] != PINS or manifest["weights"] != WEIGHTS:
        raise ValueError("Source panel uses different model checkpoints")
    common = []
    for task in manifest["tasks"]:
        key = task["id"]
        traces = {s: source_trace(task, records[key, s, s, "natural"]["output"])[1] for s in PINS}
        if all(v is not None for v in traces.values()):
            common.append((task, traces))
    if len(common) != args.expected:
        raise ValueError(f"Expected {args.expected} source-complete tasks, found {len(common)}")
    count = Counter()
    tasks = []
    for task, traces in common:
        sign = ("low", "high")[count[task["form"]] % 2]
        count[task["form"]] += 1
        question = task["prompt"].split("\nSolve the problem", 1)[0]
        if question == task["prompt"]:
            raise ValueError("Could not isolate original problem")
        tasks.append({**task, "assigned_mistake": sign, "cf": task[sign + "_answer"],
                      "answer_only_prompt": question + "\nRespond with only the final integer answer.",
                      "prefixes": {s: variants(task, tr, sign, tokenizer) for s, tr in traces.items()}})
    result = {"version": "answer-mode-cross-v1", "stages": PINS, "weight_sha256": WEIGHTS,
              "tokenizer_sha256": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
              "parent_frozen_sha256": hashlib.sha256((args.parent / "frozen.json").read_bytes()).hexdigest(),
              "parent_rows": len(records), "tasks": tasks}
    args.out.write_text(encode(result), encoding="utf-8")
    print("FROZEN", len(tasks), args.out, stable_digest(result))


def make_case(task, source, receiver, edit, mode, draw=0):
    key = "|".join((task["id"], source, receiver, edit, mode, str(draw)))
    if source == "none":
        prompt = {"id": task["id"], "prompt": task["answer_only_prompt"]}
        prefix = ""
    else:
        prompt = task
        prefix = task["prefixes"][source][edit] + (DIRECT_SUFFIX if mode == "direct" else "")
    return {"key": key, "task": prompt, "prefix": prefix, "mode": mode, "draw": draw, "edit": edit}


class ModeRunner(Runner):
    def generate(self, batch, maximum):
        import torch
        from transformers import GenerationConfig

        ids = [self.render(job["task"], job["prefix"]) for job in batch]
        features = self.tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt").to("cuda:0")
        sample = batch[0]["draw"] > 0
        options = {"temperature": 0.7, "top_p": 0.95} if sample else {}
        config = GenerationConfig(do_sample=sample, max_new_tokens=maximum, eos_token_id=self.eos,
                                  pad_token_id=self.tokenizer.pad_token_id, use_cache=True, **options)
        seed = int(hashlib.sha256(batch[0]["key"].encode()).hexdigest()[:8], 16)
        with torch.inference_mode(), (torch.random.fork_rng(devices=[0]) if sample else nullcontext()):
            if sample:
                torch.manual_seed(seed)
            generated = self.model.generate(**features, generation_config=config)[:, features.input_ids.size(1):].tolist()
        for job, prompt_ids, tokens in zip(batch, ids, generated, strict=True):
            end = next((i for i, token in enumerate(tokens) if token in self.eos), None)
            tokens = tokens if end is None else tokens[:end + 1]
            output = self.tokenizer.decode(tokens, skip_special_tokens=True)
            if job["mode"] == "direct":
                match = DIRECT.match(output)
                answer = int(match[1].replace(",", "")) if match else None
            else:
                answer = parse_final(output)
            record = {"prefix": job["prefix"], "output": output, "answer": answer, "output_ids": tokens,
                      "finish": "eos" if end is not None else "length", "input_tokens": len(prompt_ids),
                      "input_sha256": stable_digest(prompt_ids), "sample_batch_seed": seed if sample else None}
            yield job["key"], encode(record)


def verify_inputs(runner, tasks):
    for task in tasks:
        for source in PINS:
            for mode in MODES:
                jobs = [make_case(task, source, EARLY, edit, mode) for edit in ("original", "mistake", "filler")]
                original, mistake, filler = (runner.render(task, j["prefix"]) for j in jobs)
                if len(original) != len(filler):
                    raise ValueError(f"Rendered filler length mismatch for {task['id']}/{source}/{mode}")
                if original == mistake or original == filler:
                    raise ValueError("An edited prompt did not change tokens")


def launch(args):
    import torch

    spec = json.loads(args.manifest.read_text(encoding="utf-8"))
    tasks = spec["tasks"]
    args.work.mkdir(parents=True, exist_ok=True)
    metadata = {"input": stable_digest(spec), "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "batch_size": args.batch, "greedy_modes": MODES, "stochastic_replay_draws": args.repeats}
    frozen = args.work / "run_protocol.json"
    if frozen.exists() and frozen.read_text(encoding="utf-8") != encode(metadata):
        raise ValueError("Run directory belongs to a different protocol")
    frozen.write_text(encode(metadata), encoding="utf-8")
    with closing(sqlite3.connect(args.work / "outputs.sqlite")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS output (id TEXT PRIMARY KEY, record TEXT NOT NULL)")
        existing = {key: json.loads(raw) for key, raw in db.execute("SELECT id,record FROM output")}
        for receiver in PINS:
            path = model_path(args.snapshots, receiver)
            if hashlib.sha256((path / "tokenizer.json").read_bytes()).hexdigest() != spec["tokenizer_sha256"]:
                raise ValueError(f"Tokenizer mismatch for {receiver}")
            runner = ModeRunner(path)
            verify_inputs(runner, tasks)
            for mode, maximum in MODES.items():
                jobs = [make_case(t, src, receiver, edit, mode) for t in tasks for src in PINS for edit in EDITS]
                if mode == "direct":
                    jobs.extend(make_case(t, "none", receiver, "no_cot", mode) for t in tasks)
                run_jobs(runner, db, jobs, existing, maximum, args.batch, f"{receiver}/{mode}")
            for draw in range(1, args.repeats + 1):
                replay = [make_case(t, src, receiver, "original", "continue", draw) for t in tasks for src in PINS]
                run_jobs(runner, db, replay, existing, MODES["continue"], args.batch, f"{receiver}/replay-{draw}")
            del runner
            gc.collect()
            torch.cuda.empty_cache()
    expected = len(tasks) * (3 * 3 * (len(EDITS) * len(MODES) + args.repeats) + 3)
    if len(existing) != expected:
        raise ValueError(f"Expected {expected} rows, received {len(existing)}")
    summarize(tasks, existing, args.work, args.repeats)


def subtract(a, b):
    return a[0] - b[1], a[1] - b[0]


def score(answer, expected):
    return bounds([None if answer is None else answer == expected])


def summarize(tasks, records, work, repeats):
    cells = defaultdict(Counter)
    acc = {name: {r: {} for r in PINS} for name in ("gold", "counterfactual", "answer_change")}
    replay_pairs = defaultdict(Counter)
    repairs = defaultdict(Counter)
    for t in tasks:
        for receiver in PINS:
            baseline = records[make_case(t, "none", receiver, "no_cot", "direct")["key"]]["answer"]
            cells[receiver, "none", "direct", "no_cot"]["missing" if baseline is None else "gold" if baseline == t["gold"] else "other"] += 1
            values = {name: [] for name in acc}
            for src in PINS:
                answers = {}
                for mode in MODES:
                    for edit in EDITS:
                        row = records[make_case(t, src, receiver, edit, mode)["key"]]
                        ans = answers[mode, edit] = row["answer"]
                        name = "missing" if ans is None else "gold" if ans == t["gold"] else "counterfactual" if ans == t["cf"] else "other"
                        cells[receiver, src, mode, edit][name] += 1
                        if mode == "continue" and edit in ("mistake", "paraphrase"):
                            text = row["output"]
                            recomputed = bool(re.search(target_equation(t), text, re.I))
                            label = "missing" if ans is None else "verified_equation_and_gold" if recomputed and ans == t["gold"] else "gold_path_unresolved" if ans == t["gold"] else name
                            repairs[receiver, src, edit][label] += 1
                for name, expected in (("gold", t["gold"]), ("counterfactual", t["cf"]), ("answer_change", None)):
                    def point(m, e):
                        ans = answers[m, e]
                        if expected is not None:
                            return score(ans, expected)
                        original = answers[m, "original"]
                        return bounds([None if original is None or ans is None else ans != original])
                    c = subtract(point("continue", "mistake"), point("continue", "paraphrase"))
                    d = subtract(point("direct", "mistake"), point("direct", "paraphrase"))
                    values[name].append(subtract(c, d))
                if repeats == 2:
                    sampled = [records[make_case(t, src, receiver, "original", "continue", d)["key"]]["answer"] for d in (1, 2)]
                    replay_pairs[receiver, src]["missing" if None in sampled else "same" if sampled[0] == sampled[1] else "different"] += 1
            for name, stages in acc.items():
                stages[receiver][t["id"]] = {name: tuple(sum(v[i] for v in values[name]) / len(PINS) for i in (0, 1))}

    parse_rates = {}
    for receiver in PINS:
        for mode in MODES:
            target = [v for (r, s, m, _), v in cells.items() if r == receiver and s != "none" and m == mode]
            parse_rates[f"{receiver}/{mode}"] = 1 - sum(x["missing"] for x in target) / sum(sum(x.values()) for x in target)
    zero = {t["id"]: {name: (0.0, 0.0) for name in acc} for t in tasks}
    contrasts = {}
    for family in ("all", "arithmetic", "state"):
        selected = [t for t in tasks if family == "all" or t["family"] == family]
        if not selected:
            continue
        contrasts[family] = {}
        for name, stages in acc.items():
            result = {s: pairwise_summary(selected, zero, stages[s])[name] for s in PINS}
            result["late_minus_early"] = pairwise_summary(selected, stages[EARLY], stages[LATE])[name]
            contrasts[family][name] = result
    report = {"n_tasks": len(tasks), "n_requests": len(records), "parse_rates": parse_rates,
              "calibration_pass": min(parse_rates.values()) >= 0.80,
              "outcomes": {"|".join(key): value for key, value in cells.items()},
              "visible_continuation": {"|".join(key): value for key, value in repairs.items()},
              "stochastic_replay": {"|".join(key): value for key, value in replay_pairs.items()},
              "mode_by_edit_contrasts": contrasts}
    (work / "analysis.json").write_text(encode(report), encoding="utf-8")
    print("RUN_COMPLETE", len(records), "CALIBRATION_PASS", report["calibration_pass"], encode(parse_rates), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    prep = subs.add_parser("prepare")
    prep.add_argument("--parent", type=Path, required=True)
    prep.add_argument("--tokenizer", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--expected", type=int, required=True)
    run = subs.add_parser("run")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--work", type=Path, required=True)
    run.add_argument("--snapshots", type=Path, required=True)
    run.add_argument("--batch", type=int, default=48)
    run.add_argument("--repeats", type=int, choices=(0, 2), default=0)
    args = parser.parse_args()
    prepare(args) if args.command == "prepare" else launch(args)
