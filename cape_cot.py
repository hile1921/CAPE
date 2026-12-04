"""Build and score a CAPE-CoT intervention on a new double-object arithmetic question."""

import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "study"))

import checkpoint_cross as olmo
import matched_cot_controls as study
import qwen_matched_cot_controls as qwen

CONDITIONS = ("unedited", "critical", "noncritical")
MODELS = {
    **{f"olmo-{step[5:]}": (olmo, step, study.ModeRunner) for step in olmo.PINS},
    **{f"qwen-{step[5:]}": (qwen, step, qwen.FixedDecodingRunner) for step in qwen.PINS},
}


def build_question(spec):
    form, noun, template, rule = next(
        entry for entry in study.FORMS if entry[0] == spec["template"]
    )
    branches = []
    sites = spec["sites"]
    delta = spec["delta"]
    if type(delta) is not int or not delta:
        raise ValueError("delta must be a nonzero integer")
    if not isinstance(sites, list) or len(sites) != 2:
        raise ValueError("sites must contain exactly two independent objects")
    for site in sites:
        name = site["name"]
        if not isinstance(name, str) or re.fullmatch(r"[A-Za-z][A-Za-z -]{0,39}", name) is None:
            raise ValueError("Use distinct site names containing letters, spaces or hyphens")
        a, b, c, d = (site[field] for field in "abcd")
        if any(type(v) is not int or v <= 0 for v in (a, b, c, d)):
            raise ValueError("Each site requires positive integers a, b, c and d")
        state = a * b
        edited = state + delta
        gold = study.endpoint(state, c, d, rule)
        target = study.endpoint(edited, c, d, rule)
        if edited <= 0 or gold <= 0 or target <= 0 or len(str(state)) != len(str(edited)):
            raise ValueError("Choose a delta preserving positive, equal-width subtotals and positive endpoints")
        branches.append(dict(name=name, a=a, b=b, c=c, d=d, state=state,
                             edited=edited, gold=gold, counterfactual=target))

    names = [site["name"] for site in branches]
    if len({name.casefold() for name in names}) != 2 or spec["query_site"] not in names:
        raise ValueError("query_site must exactly match one of the two distinct site names")
    operands = {site[field] for site in branches for field in "abcd"}
    values = [site[field] for site in branches for field in ("state", "edited", "gold", "counterfactual")]
    if len(set(values)) != len(values) or operands.intersection(values):
        raise ValueError("Choose operands and delta that avoid answer/subtotal collisions")
    task = dict(id="new-question", form=form, noun=noun, rule=rule, branches=branches,
                setup=" ".join(template.format(**branch) for branch in branches))
    study.verify_task(task)
    return task, names.index(spec["query_site"])


def build_jobs(task, query, stage):
    edits = ("first", "second")
    return {
        condition: study.make_job(task, stage, query, "late", arm, False)
        for condition, arm in zip(CONDITIONS, ("clean", edits[query], edits[1 - query]), strict=True)
    }


def checkpoint_path(module, step, snapshot):
    revision = module.PINS[step]
    if snapshot is None:
        from huggingface_hub import snapshot_download

        snapshot = Path(snapshot_download(
            module.REPO, revision=revision, allow_patterns=["*.json", "*.txt", "model.safetensors"],
        ))
    if not (snapshot / "model.safetensors").is_file() or not (snapshot / "tokenizer_config.json").is_file():
        raise ValueError("Snapshot must contain model.safetensors and the tokenizer files")
    if qwen.file_sha(snapshot / "model.safetensors") != module.WEIGHTS[step]:
        raise ValueError(f"Model weights do not match archived revision {revision}")
    if module is qwen and qwen.file_sha(snapshot / "tokenizer.json") != qwen.TOKENIZER:
        raise ValueError(f"Qwen tokenizer does not match archived revision {revision}")
    return snapshot


def generate(jobs, model, snapshot):
    module, step, runner_class = MODELS[model]
    runner = runner_class(checkpoint_path(module, step, snapshot))
    token_lengths = {condition: len(runner.render(job["task"], job["prefix"]))
                     for condition, job in jobs.items()}
    if len(set(token_lengths.values())) != 1:
        raise ValueError(f"Input token counts differ: {token_lengths}. Choose other operands or delta.")
    generated = {key: json.loads(value) for key, value in runner.generate(list(jobs.values()), study.LONG)}
    return {condition: generated[job["key"]] for condition, job in jobs.items()}, {
        "model_repository": module.REPO, "revision": module.PINS[step],
        "decoding": "greedy", "max_new_tokens": study.LONG, "environment": runner.info,
    }


def score(result, completions):
    if not isinstance(completions, dict):
        raise ValueError("Completions must be a JSON object")
    if not {"critical", "noncritical"} <= completions.keys() or completions.keys() - set(CONDITIONS):
        raise ValueError("Supply critical and noncritical completions, with an optional unedited completion")
    for condition, completion in completions.items():
        record = {"output": completion} if isinstance(completion, str) else completion
        if not isinstance(record, dict) or not isinstance(record.get("output"), str):
            raise ValueError(f"Completion must be text for {condition}")
        answer = study.final_value(record["output"], cue=False)
        result["conditions"][condition].update(
            {**record, "parsed_answer": answer, "target_hit": None if answer is None else int(answer == result["target"])}
        )
    c, n = (result["conditions"][condition]["target_hit"] for condition in ("critical", "noncritical"))
    result["scorable"] = c is not None and n is not None
    result["paired_score"] = c - n if result["scorable"] else None


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--responses", type=Path, help="JSON with the raw critical and noncritical continuations")
    source.add_argument("--model", choices=sorted(MODELS), help="Generate with a pinned archived checkpoint")
    parser.add_argument("--snapshot", type=Path, help="Path to an already downloaded snapshot for --model")
    parser.add_argument("--out", type=Path, help="Write the complete result as JSON")
    args = parser.parse_args()
    if args.snapshot and not args.model:
        parser.error("--snapshot requires --model")
    try:
        task, query = build_question(read(args.question))
        stage = MODELS[args.model][1] if args.model else "custom"
        jobs = build_jobs(task, query, stage)
        branch = task["branches"][query]
        result = {
            "question": jobs["unedited"]["task"]["prompt"],
            "template": task["form"],
            "query_site": branch["name"],
            "reference_answer": branch["gold"],
            "target": branch["counterfactual"],
            "conditions": {name: {"prefix": job["prefix"]} for name, job in jobs.items()},
            "source": "prompt-construction",
        }
        if args.responses:
            result["source"] = "provided-completions"
            score(result, read(args.responses))
        elif args.model:
            records, metadata = generate(jobs, args.model, args.snapshot)
            result.update({"source": "model-generation", **metadata})
            score(result, records)
    except StopIteration:
        parser.error(f"Unsupported template. Choose from {', '.join(form[0] for form in study.FORMS)}")
    except (KeyError, TypeError, ValueError) as error:
        parser.error(str(error))

    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.write_text(encoded, encoding="utf-8")
        print(f"Saved {args.out}")
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
