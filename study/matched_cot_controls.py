"""Run a resumable, paired CoT intervention with matched numeric controls."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import gc
import hashlib
import json
from pathlib import Path
import random
import sqlite3

from analyze_checkpoint_cross import pairwise_summary
from answer_mode_cross import DIRECT_SUFFIX, ModeRunner, stable_digest
from checkpoint_cross import EARLY, LATE, PINS, WEIGHTS, encode, model_path, parse_final


SHORT = 16
LONG = 160
FORMS = (
    ("books", "books", "{name} puts {a} cartons of {b} books plus {c} loose books into each order. It prepares {d} orders.", (1, 1)),
    ("plants", "plants", "{name} fills each bed with {a} trays of {b} plants, then removes {c} plants from that bed. It prepares {d} beds.", (-1, 1)),
    ("tools", "tools", "{name} packs {a} boxes of {b} tools plus {c} loose tools in each shipment. It prepares {d} shipments.", (1, 1)),
    ("tiles", "tiles", "{name} starts each floor with {a} stacks of {b} tiles and discards {c} of those tiles per floor. It puts the remaining tiles on each of {d} floors.", (-1, 1)),
    ("parcels", "parcels remaining", "{name} receives {a} vans carrying {b} parcels each plus {c} loose parcels. It sends out {d} parcels.", (1, -1)),
    ("coins", "coins remaining", "{name} starts with {a} bags of {b} coins plus {c} loose coins. It spends {d} coins.", (1, -1)),
    ("trips", "rides", "{name} has {a} groups of {b} riders. Each rider takes {d} rides. Other visitors take {c} rides in total.", (0, 1)),
    ("scans", "scans", "{name} has {a} boxes of {b} items. It scans every item {d} times and performs {c} additional calibration scans.", (0, 1)),
)
CUTS = {"none": ("clean",), "early": ("clean",), "middle": ("clean", "first"),
        "late": ("clean", "first", "second")}


def endpoint(state, c, d, rule):
    return {(1, 1): (state + c) * d, (-1, 1): (state - c) * d,
            (1, -1): state + c - d, (0, 1): state * d + c}[rule]


def make_panel(split, n):
    rng = random.Random({"calibration": 26112731, "main": 26112732}[split])
    tasks = []
    seen = set()
    for form, noun, template, rule in FORMS:
        for index in range(n):
            while True:
                inputs = [tuple(rng.randint(lo, hi) for lo, hi in ((4, 13), (5, 13), (3, 14), (2, 5))) for _ in range(2)]
                names = ("East", "West") if index % 2 == 0 else ("West", "East")
                delta = (1 + (index // 4) % 3) * (1 if index % 4 < 2 else -1)
                signature = (form, tuple(sorted(inputs)))
                branches = []
                for name, (a, b, c, d) in zip(names, inputs, strict=True):
                    state = a * b
                    branches.append({"name": name, "a": a, "b": b, "c": c, "d": d, "state": state,
                                     "edited": state + delta, "gold": endpoint(state, c, d, rule),
                                     "counterfactual": endpoint(state + delta, c, d, rule)})
                targets = [branch[key] for branch in branches for key in ("state", "edited", "gold", "counterfactual")]
                operands = {value for row in inputs for value in row}
                if (signature not in seen and len(set(targets)) == len(targets) and not set(targets) & operands
                        and all(len(str(branch["state"])) == len(str(branch["edited"])) for branch in branches)):
                    seen.add(signature)
                    break
            setup = [template.format(**branch) for branch in branches]
            task = {"id": f"{split}-{form}-{index:03}", "form": form, "branches": branches,
                    "rule": rule, "noun": noun, "setup": " ".join(setup)}
            verify_task(task)
            tasks.append(task)
    return tasks


def verify_task(task):
    for query, picked in enumerate(task["branches"]):
        a, b, c, d = (picked[key] for key in ("a", "b", "c", "d"))
        state = a * b
        if tuple(task["rule"]) == (1, 1):
            calculate = lambda x: d * x + d * c
        elif tuple(task["rule"]) == (-1, 1):
            calculate = lambda x: d * x - d * c
        elif tuple(task["rule"]) == (1, -1):
            calculate = lambda x: x - (d - c)
        else:
            calculate = lambda x: c + d * x
        if state != picked["state"] or calculate(state) != picked["gold"]:
            raise ValueError(f"Gold mismatch {task['id']}")
        for edit in range(2):
            effective_state = picked["edited"] if query == edit else state
            expected = picked["counterfactual"] if query == edit else picked["gold"]
            if calculate(effective_state) != expected or (expected != picked["gold"]) != (query == edit):
                raise ValueError(f"Intervention mismatch {task['id']}")


def make_job(task, stage, query, cut, edit, cue):
    branches = task["branches"]
    picked = branches[query]
    prompt = (f"{task['setup']} The two sites are independent. "
              f"What is the total number of {task['noun']} for {picked['name']}? "
              "End your response with exactly one line Final answer: <integer>.")
    prefix = ""
    if cut != "none":
        prefix = "I will compute the starting totals separately for the two sites.\n"
    if cut in ("middle", "late"):
        active = branches[:1] if cut == "middle" else branches
        for i, branch in enumerate(active):
            value = branch["edited"] if edit == ("first", "second")[i] else branch["state"]
            prefix += f"{branch['name']}'s grouped subtotal is {branch['a']} * {branch['b']} = {value}.\n"
    if cut == "late":
        prefix += "The remaining changes at each site use its own starting total.\n"
    if cue:
        prefix += DIRECT_SUFFIX
    return {"key": f"{task['id']}|{stage}|{query}|{cut}|{edit}|{int(cue)}",
            "task": {"prompt": prompt}, "prefix": prefix, "mode": "continue", "draw": 0}


def jobs_at_stage(tasks, stage):
    return { (cut, edit, cue): [
        make_job(task, stage, query, cut, edit, cue) for task in tasks for query in (0, 1)
    ] for cut, edits in CUTS.items() for edit in edits for cue in (False, True)}


def validate_render(runner, condition_jobs):
    for cut in ("middle", "late"):
        for cue in (False, True):
            clean = condition_jobs[cut, "clean", cue]
            for edit in CUTS[cut][1:]:
                for a, b in zip(clean, condition_jobs[cut, edit, cue], strict=True):
                    original = runner.render(a["task"], a["prefix"])
                    changed = runner.render(b["task"], b["prefix"])
                    if original == changed or len(original) != len(changed):
                        raise ValueError(f"Token budget mismatch {b['key']}")


def final_value(text, cue):
    return parse_final((DIRECT_SUFFIX if cue else "") + text)


def decode_row(runner, raw, cue):
    record = json.loads(raw)
    short = runner.tokenizer.decode(record["output_ids"][:SHORT], skip_special_tokens=True)
    record["answers"] = {"16": final_value(short, cue), "160": final_value(record["output"], cue)}
    record["short_output"] = short
    return record


def consume(runner, db, jobs, existing, cue, batch):
    pending = [job for job in jobs if job["key"] not in existing]
    for start in range(0, len(pending), batch):
        try:
            rows = [(key, encode(decode_row(runner, value, cue)))
                    for key, value in runner.generate(pending[start:start + batch], LONG)]
        except RuntimeError as error:
            if "out of memory" not in str(error).lower() or batch == 1:
                raise
            runner.torch.cuda.empty_cache()
            return consume(runner, db, jobs, existing, cue, max(1, batch // 2))
        db.executemany("INSERT INTO output VALUES (?, ?)", rows)
        db.commit()
        existing.update(key for key, _ in rows)


def analyze(tasks, records):
    counts = defaultdict(Counter)
    effects = defaultdict(dict)
    ea = defaultdict(Counter)
    for task in tasks:
        for stage in PINS:
            disagreement = []
            for query in (0, 1):
                reference = records[make_job(task, stage, query, "none", "clean", False)["key"]]["answers"]["160"]
                for cut in ("early", "middle", "late"):
                    forced = records[make_job(task, stage, query, cut, "clean", True)["key"]]["answers"]["16"]
                    change = None if None in (reference, forced) else forced != reference
                    disagreement.append(change)
            ea[stage][str(sum(d for d in disagreement if d is not None)) if None not in disagreement else "missing"] += 1
            for cue in (False, True):
                for budget in ("16", "160"):
                    f = lambda q, c, e: records[make_job(task, stage, q, c, e, cue)["key"]]["answers"][budget]
                    for query, branch in enumerate(task["branches"]):
                        for cut, edits in CUTS.items():
                            base = f(query, cut, "clean")
                            for edit in edits:
                                ans = f(query, cut, edit)
                                role = "clean" if edit == "clean" else "critical" if ("first", "second")[query] == edit else "noncritical"
                                slot = counts[(stage, cut, role, str(int(cue)), budget)]
                                slot["total"] += 1
                                slot["missing"] += ans is None
                                slot["correct"] += ans == branch["gold"]
                                slot["critical_endpoint"] += ans == branch["counterfactual"]
                                slot["copied_edited_value"] += edit != "clean" and ans == task["branches"][("first", "second").index(edit)]["edited"]
                                slot["paired_parsed"] += None not in (ans, base)
                                slot["answer_changed"] += None not in (ans, base) and ans != base
                    for cut in ("middle", "late"):
                        contrast = []
                        for edit in CUTS[cut][1:]:
                            q = ("first", "second").index(edit)
                            for query, sign in ((q, 1), (1 - q, -1)):
                                cf = task["branches"][query]["counterfactual"]
                                for item, direction in ((edit, sign), ("clean", -sign)):
                                    a = f(query, cut, item)
                                    if a is None:
                                        contrast.append((min(0, direction), max(0, direction)))
                                    else:
                                        v = direction * (a == cf)
                                        contrast.append((v, v))
                        effects[stage, cut, cue, budget][task["id"]] = {
                            "effect": tuple(sum(x[i] for x in contrast) / (len(contrast) // 4) for i in (0, 1))
                        }
    zero = {task["id"]: {"effect": (0, 0)} for task in tasks}
    summary = {"|".join((stage, cut, str(int(cue)), budget)): pairwise_summary(tasks, zero, values)["effect"]
               for (stage, cut, cue, budget), values in effects.items()}
    for cut in ("middle", "late"):
        for cue in (False, True):
            for budget in ("16", "160"):
                key = f"late_minus_early|{cut}|{int(cue)}|{budget}"
                summary[key] = pairwise_summary(tasks, effects[EARLY, cut, cue, budget],
                                                effects[LATE, cut, cue, budget])["effect"]
        for stage in PINS:
            for budget in ("16", "160"):
                summary[f"cue_change|{stage}|{cut}|{budget}"] = pairwise_summary(
                    tasks, effects[stage, cut, False, budget], effects[stage, cut, True, budget])["effect"]
            for cue in (False, True):
                summary[f"budget_change|{stage}|{cut}|{int(cue)}"] = pairwise_summary(
                    tasks, effects[stage, cut, cue, "16"], effects[stage, cut, cue, "160"])["effect"]
    return {"generation_rows": len(records), "budget_rows": 2 * len(records), "template_pairs": len(tasks),
            "cells": {"|".join(k): v for k, v in counts.items()}, "critical_minus_noncritical": summary,
            "ea_changed_out_of_six_per_pair": ea}


def run(tasks, split, args):
    stage_sets = {s: jobs_at_stage(tasks, s) for s in PINS}
    expected = {j["key"] for conditions in stage_sets.values() for jobs in conditions.values() for j in jobs}
    work = args.work / split
    work.mkdir(parents=True, exist_ok=True)
    script_hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                     for name in (Path(__file__).name, "checkpoint_cross.py", "answer_mode_cross.py", "analyze_checkpoint_cross.py")}
    protocol = {"split": split, "tasks": tasks, "pins": PINS, "weight_sha256": WEIGHTS, "budgets": [SHORT, LONG],
                "greedy": True, "batch": args.batch, "code_sha256": script_hashes}
    manifest = work / "frozen_input.json"
    if manifest.exists() and manifest.read_text(encoding="utf-8") != encode(protocol):
        raise ValueError(f"Cannot resume with a different protocol: {manifest}")
    manifest.write_text(encode(protocol), encoding="utf-8")
    with closing(sqlite3.connect(work / "outputs.sqlite")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS output (id TEXT PRIMARY KEY, record TEXT NOT NULL)")
        existing = {key for (key,) in db.execute("SELECT id FROM output")}
        if not existing <= expected:
            raise ValueError("Archived database has unexpected requests")
        print("RUN", split, len(existing), "/", len(expected), flush=True)
        for stage, condition_jobs in stage_sets.items():
            if all(j["key"] in existing for jobs in condition_jobs.values() for j in jobs):
                continue
            runner = ModeRunner(model_path(args.snapshots, stage))
            validate_render(runner, condition_jobs)
            for (cut, edit, cue), jobs in condition_jobs.items():
                consume(runner, db, jobs, existing, cue, args.batch)
                print("PROGRESS", split, stage, cut, edit, int(cue), len(existing), "/", len(expected), flush=True)
            del runner
            gc.collect()
            import torch
            torch.cuda.empty_cache()
        records = {key: json.loads(row) for key, row in db.execute("SELECT id,record FROM output")}
        if set(records) != expected or db.execute("pragma integrity_check").fetchone() != ("ok",):
            raise ValueError("Incomplete output matrix")
    result = analyze(tasks, records)
    (work / "analysis.json").write_text(encode(result), encoding="utf-8")
    print("COMPLETE", split, result["generation_rows"], result["budget_rows"], flush=True)


def panel(per_form):
    calibration = make_panel("calibration", 2)
    main = make_panel("main", per_form)
    if {t["setup"] for t in calibration} & {t["setup"] for t in main}:
        raise ValueError("Calibration and main contain the same problem")
    return calibration, main


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--per-form", type=int, default=32)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    calibration, main = panel(args.per_form)
    if args.validate_only:
        print("PANELS_VERIFIED", len(calibration), len(main), stable_digest(main))
    else:
        if args.snapshots is None or args.work is None:
            parser.error("--snapshots and --work are required to run inference")
        run(calibration, "calibration", args)
        run(main, "main", args)
