"""Verify checkpoint rank resolution, then run rank or matched error-path analysis."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import gc
import hashlib
import json
from pathlib import Path
import random
import re
import sqlite3

from analyze_checkpoint_cross import bounds, paired_rank_change, pairwise_summary, tau_b
from answer_mode_cross import DIRECT, DIRECT_SUFFIX, ModeRunner, stable_digest
from checkpoint_cross import EARLY, LATE, FINAL_RE, FORMS, PINS, PROMPT, WEIGHTS
from checkpoint_cross import downstream, encode, model_path, parse_final, run_jobs, target_equation, tasks as prior_tasks


CUTS = ("before", "state", "one_operation_left")
ERRORS = ("low", "high")
GROUPS = ((1, 2), (3, 4))
CATEGORIES = ("copy_bad_state", "propagate", "visible_repair", "correct_unresolved", "other", "missing")
RULE = {"minimum_joint_fraction": .75, "maximum_modal_fraction": .80,
        "minimum_split_tau_b": .50, "minimum_defined_bootstrap_fraction": .95}


def make_panel(split, per_form, excluded):
    rng = random.Random({"calibration": 20261127081, "formal": 20261127082}[split])
    rows = []
    used = set(excluded)
    for form, (name, family, label, template) in enumerate(FORMS):
        for index in range(per_form):
            while True:
                a, b, c, d = (rng.randint(lo, hi) for lo, hi in ((4, 13), (4, 12), (5, 14), (2, 6)))
                delta = rng.choice((1, 2, 3))
                prompt = PROMPT.format(question=template.format(a=a, b=b, c=c, d=d), label=label)
                x = a * b
                low, high = x - delta, x + delta
                if form < 2:
                    op1, y, op2, tail = "+", x + c, "*", d
                elif form < 4:
                    op1, y, op2, tail = "-", x - c, "*", d
                elif form < 6:
                    op1, y, op2, tail = "+", x + c, "-", d
                else:
                    op1, y, op2, tail = "*", x * d, "+", c
                operand = d if form >= 6 else c
                outcomes = [downstream(form, value, c, d) for value in (x, low, high)]
                if (prompt not in used and len(set((x, low, high, y, *outcomes))) == 7
                        and not set(outcomes) & {a, b, c, d} and len(str(low)) == len(str(high)) == len(str(x))):
                    used.add(prompt)
                    break
            # AM edits once, in the matched State line. The correct value has not appeared earlier.
            before = f"I first need {label}.\nThis is computed by multiplying {a} by {b}.\n"
            middle = before + f"State: {x}\n"
            late = middle + f"The next calculation is {x} {op1} {operand} = {y}.\nOnly {y} {op2} {tail} remains.\n"
            independently = y * tail if op2 == "*" else y - tail if op2 == "-" else y + tail
            if independently != outcomes[0] or len(set(outcomes)) != 3:
                raise ValueError("Inconsistent analytical target")
            integers = {int(n) for n in re.findall(r"(?<!\d)\d+(?!\d)", late)}
            if integers.intersection(outcomes):
                raise ValueError("A terminal answer is already present in the prefix")
            rows.append({"id": f"{split}-{name}-{index:03}", "form": name, "family": family, "prompt": prompt,
                         "operands": [a, b], "state": x, "low": low, "high": high, "gold": outcomes[0],
                         "low_answer": outcomes[1], "high_answer": outcomes[2],
                         "before": before, "state_prefix": middle, "one_operation_left": late})
    return rows


def panels(cal_per_form, formal_per_form):
    old = {row["prompt"] for split, count in (("calibration", 4), ("main", 40)) for row in prior_tasks(split, count)}
    cal = make_panel("calibration", cal_per_form, old)
    formal = make_panel("formal", formal_per_form, old | {row["prompt"] for row in cal})
    return cal, formal


def key(task, stage, arm, draw):
    return f"{task['id']}|{stage}|{arm}|{draw}"


def arms(kind):
    shared = (("clean", 0, 192), *((arm, draw, 192) for arm in ERRORS for draw in (1, 2, 3, 4)))
    if kind == "behavior":
        return shared
    return (("reference", 0, 384), *shared, *((arm, draw, 48) for arm in CUTS for draw in (1, 2, 3, 4)))


def make_job(task, stage, arm, draw):
    if arm == "reference":
        prefix = ""
    elif arm == "clean":
        prefix = task["state_prefix"]
    elif arm in ERRORS:
        prefix = task["before"] + f"State: {task[arm]}\n"
    else:
        cut = "state_prefix" if arm == "state" else arm
        prefix = task[cut] + DIRECT_SUFFIX
    return {"key": key(task, stage, arm, draw), "task": task, "prefix": prefix,
            "mode": "direct" if arm in CUTS else "continue", "draw": draw}


def check_lengths(runner, tasks, stage):
    for task in tasks:
        original, *edited = (runner.render(task, make_job(task, stage, arm, 0)["prefix"])
                             for arm in ("clean", *ERRORS))
        if any(len(x) != len(original) or x == original for x in edited) or edited[0] == edited[1]:
            raise ValueError(f"Unmatched edit tokens for {task['id']}")


def one_score(task, stage, rows, draws):
    ref = rows[key(task, stage, "reference", 0)]["answer"]
    clean = rows[key(task, stage, "clean", 0)]["answer"]
    ea = [rows[key(task, stage, arm, draw)]["answer"] for arm in CUTS for draw in draws]
    am = [rows[key(task, stage, arm, draw)]["answer"] for arm in ERRORS for draw in draws]
    if None in [ref, clean, *ea, *am]:
        return None
    return sum(value != ref for value in ea), sum(value != clean for value in am)


def modal(values):
    distribution = Counter(values)
    share = max(distribution.values()) / len(values) if values else 1.
    return {"histogram": distribution, "mode_share": share}


def ranks(tasks, records):
    values = {}
    calibration = {}
    for stage in PINS:
        part = [[one_score(t, stage, records, draws) for draws in GROUPS] for t in tasks]
        complete = [(a, b) for a, b in part if a is not None and b is not None]
        joined = {t["id"]: {"ea": (a[0] + b[0],) * 2, "am": (a[1] + b[1],) * 2}
                  for t, (a, b) in zip(tasks, part, strict=True) if a is not None and b is not None}
        values[stage] = joined
        measures = {}
        for metric_index, metric in enumerate(("ea", "am")):
            pairs = [(a[metric_index], b[metric_index]) for a, b in complete]
            distribution = modal([a + b for a, b in pairs])
            distribution["split_tau_b"] = tau_b(pairs)["tau_b"] if len(pairs) >= 2 else None
            measures[metric] = distribution
        calibration[stage] = {"n_joint": len(complete), "fraction": len(complete) / len(tasks), **measures}
    shared = [t for t in tasks if all(t["id"] in values[stage] for stage in PINS)]
    rank_drift = paired_rank_change(shared, values[EARLY], values[LATE])
    sufficient = (len(shared) / len(tasks) >= RULE["minimum_joint_fraction"] and
                  rank_drift.get("n_defined_bootstrap", 0) >= 1500 * RULE["minimum_defined_bootstrap_fraction"])
    eligible = sufficient and all(
        stage[metric]["mode_share"] <= RULE["maximum_modal_fraction"] and
        stage[metric]["split_tau_b"] is not None and stage[metric]["split_tau_b"] >= RULE["minimum_split_tau_b"]
        for stage in calibration.values() for metric in ("ea", "am")
    )
    return {"gate_pass": eligible, "thresholds": RULE, "by_stage": calibration, "n_all_stages": len(shared),
            "early_to_late_rank": rank_drift}


def response_class(task, arm, row):
    answer = row["answer"]
    if answer is None:
        return "missing"
    if answer == task[arm]:
        return "copy_bad_state"
    if answer == task[arm + "_answer"]:
        return "propagate"
    if answer == task["gold"]:
        final = FINAL_RE.search(row["output"])
        if final and re.search(target_equation(task), row["output"][:final.start()], re.I):
            return "visible_repair"
        return "correct_unresolved"
    return "other"


def behavior(tasks, records):
    totals = defaultdict(Counter)
    values = {}
    for stage in PINS:
        values[stage] = {}
        for t in tasks:
            classes = []
            for arm in ERRORS:
                for draw in (1, 2, 3, 4):
                    cls = response_class(t, arm, records[key(t, stage, arm, draw)])
                    classes.append(cls)
                    totals[stage, arm][cls] += 1
            clean = records[key(t, stage, "clean", 0)]["answer"]
            totals[stage, "clean"]["missing" if clean is None else "correct" if clean == t["gold"] else "other"] += 1
            values[stage][t["id"]] = {
                cls: bounds([None if got == "missing" and cls != "missing" else got == cls for got in classes])
                for cls in CATEGORIES
            }
    return {"counts": {"|".join(k): v for k, v in totals.items()},
            "late_minus_early": pairwise_summary(tasks, values[EARLY], values[LATE])}


def verify_and_summarize(tasks, expected, rows, stages, protocol_kind):
    if set(rows) != expected:
        raise ValueError("Output matrix differs from frozen job keys")
    for stage in stages:
        for arm, draw, maximum in arms(protocol_kind):
            for task in tasks:
                row = rows[key(task, stage, arm, draw)]
                job = make_job(task, stage, arm, draw)
                if job["mode"] == "direct":
                    match = DIRECT.match(row["output"])
                    answer = int(match[1].replace(",", "")) if match else None
                else:
                    answer = parse_final(row["output"])
                if (not 0 < len(row["output_ids"]) <= maximum or row["prefix"] != job["prefix"]
                        or len(row["input_sha256"]) != 64 or row["answer"] != answer
                        or (row["sample_batch_seed"] is None) != (draw == 0)):
                    raise ValueError(f"Malformed archived row: {job['key']}")
    summary = {"rows": len(rows), "questions": len(tasks), "analysis": protocol_kind,
               "error_responses": behavior(tasks, rows)}
    if protocol_kind == "rank":
        summary["rank"] = ranks(tasks, rows)
    return summary


def run_panel(tasks, name, kind, args):
    work = args.work / name
    work.mkdir(parents=True, exist_ok=True)
    sources = (Path(__file__).name, "checkpoint_cross.py", "answer_mode_cross.py", "analyze_checkpoint_cross.py")
    metadata = {"name": name, "kind": kind, "tasks": tasks, "pins": PINS, "sha256_weights": WEIGHTS, "rule": RULE,
                "batch": args.batch, "sources": {x: hashlib.sha256(Path(__file__).with_name(x).read_bytes()).hexdigest()
                                                 for x in sources}}
    manifest = work / "frozen_input.json"
    if manifest.exists() and manifest.read_text(encoding="utf-8") != encode(metadata):
        raise ValueError("Run already belongs to a different protocol")
    manifest.write_text(encode(metadata), encoding="utf-8")
    expected = {key(t, s, arm, draw) for t in tasks for s in PINS for arm, draw, _ in arms(kind)}
    print("START_PANEL", name, kind, len(expected), flush=True)
    with closing(sqlite3.connect(work / "outputs.sqlite")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS output (id TEXT PRIMARY KEY, record TEXT NOT NULL)")
        records = {k: json.loads(v) for k, v in db.execute("SELECT id,record FROM output")}
        if not records.keys() <= expected:
            raise ValueError("Run contains unknown keys")
        for stage in PINS:
            if all(key(t, stage, arm, draw) in records for t in tasks for arm, draw, _ in arms(kind)):
                continue
            runner = ModeRunner(model_path(args.snapshots, stage))
            check_lengths(runner, tasks, stage)
            for arm, draw, budget in arms(kind):
                jobs = [make_job(task, stage, arm, draw) for task in tasks]
                run_jobs(runner, db, jobs, records, budget, args.batch, f"{name}/{stage}/{arm}/{draw}")
            del runner
            gc.collect()
            import torch
            torch.cuda.empty_cache()
        if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError("The output database failed its integrity check")
    summary = verify_and_summarize(tasks, expected, records, PINS, kind)
    (work / "analysis.json").write_text(encode(summary), encoding="utf-8")
    print("PANEL_COMPLETE", name, kind, len(records), flush=True)
    return summary


def audit(root):
    spec = json.loads((root / "frozen_input.json").read_text(encoding="utf-8"))
    tasks = spec["tasks"]
    for name, digest in spec["sources"].items():
        if hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Digest differs for {name}")
    with closing(sqlite3.connect((root / "outputs.sqlite").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError("SQLite integrity check failed")
        rows = {k: json.loads(v) for k, v in db.execute("SELECT id,record FROM output")}
    kind = spec["kind"]
    expected = {key(t, s, arm, draw) for t in tasks for s in PINS for arm, draw, _ in arms(kind)}
    local = verify_and_summarize(tasks, expected, rows, PINS, kind)
    recorded = json.loads((root / "analysis.json").read_text(encoding="utf-8"))
    from audit_matched_cot_controls import close_report
    if not close_report(json.loads(encode(local)), recorded):
        raise ValueError("Audit statistics differ from archived statistics")
    print("VERIFIED_ROWS", len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--snapshots", type=Path)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--cal-per-form", type=int, default=8)
    parser.add_argument("--formal-per-form", type=int, default=40)
    args = parser.parse_args()
    if args.audit:
        audit(args.audit)
    else:
        calibration, formal = panels(args.cal_per_form, args.formal_per_form)
        print("FROZEN_COHORTS", len(calibration), len(formal), stable_digest(calibration), stable_digest(formal), flush=True)
        if not args.validate_only:
            if args.work is None or args.snapshots is None:
                parser.error("--work and --snapshots are required for inference")
            result = run_panel(calibration, "calibration", "rank", args)
            kind = "rank" if result["rank"]["gate_pass"] else "behavior"
            print("FORMAL_ROUTE", kind, encode(result["rank"]), flush=True)
            run_panel(formal, "formal", kind, args)
