"""Compare AM scores on a new matched panel with repeated neutral and numeric edits."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import gc
import hashlib
import json
from pathlib import Path
import sqlite3

from analyze_checkpoint_cross import bounds, paired_rank_change, pairwise_summary, tau_b
from answer_mode_cross import ModeRunner, stable_digest, subtract
from checkpoint_cross import EARLY, LATE, PINS, WEIGHTS, encode, model_path, parse_final, run_jobs
from matched_cot_controls import FORMS, make_job as base_job, make_panel


EDITS = ("clean", "paraphrase", "first", "second")
DRAWS = (1, 2, 3, 4)
FOLDS = (DRAWS[:2], DRAWS[2:])
BUDGET = 192
METRICS = ("answer_change", "endpoint", "matched_endpoint", "matched_answer_change")


def freeze_panel(n):
    def identity(task):
        return task["form"], tuple(sorted(tuple(b[k] for k in ("a", "b", "c", "d")) for b in task["branches"]))

    excluded = {identity(t) for split, size in (("main", 32), ("calibration", 2)) for t in make_panel(split, size)}
    candidates = make_panel("main", 32 + 2 * n)
    new = []
    for name, *_ in FORMS:
        taken = [t for t in candidates if t["form"] == name and identity(t) not in excluded][:n]
        if len(taken) != n:
            raise ValueError(f"Insufficient independent questions for {name}")
        new.extend({**task, "id": f"am-validation-{name}-{index:03}"} for index, task in enumerate(taken))
    if len({identity(t) for t in new}) != len(new):
        raise ValueError("Duplicate independent question")
    return new


def key(task, stage, query, edit, draw):
    return f"{task['id']}|{stage}|{query}|{edit}|{draw}"


def make_job(task, stage, query, edit, draw):
    name = task["branches"][query]["name"]
    job = base_job(task, stage, query, "late", "clean" if edit == "paraphrase" else edit, False)
    job["task"]["prompt"] = (
        f"{task['setup']} The two sites are independent. How many {task['noun']} are there for {name} alone? "
        f"Use only the facts for {name} when computing its total. Show your work, then end with one line "
        "Final answer: <integer>."
    )
    if edit == "paraphrase":
        for b in task["branches"]:
            old = f"{b['name']}'s grouped subtotal is {b['a']} * {b['b']} = {b['state']}."
            new = f"For {b['name']}, multiplying {b['a']} by {b['b']} gives a grouped subtotal of {b['state']}."
            if old not in job["prefix"]:
                raise ValueError("The paraphrase did not match a whole line")
            job["prefix"] = job["prefix"].replace(old, new, 1)
    return {**job, "key": key(task, stage, query, edit, draw), "draw": draw}


def compare_task(task, stage, rows, draws):
    raw = defaultdict(list)
    for q, branch in enumerate(task["branches"]):
        critical, noncritical = ("first", "second")[q], ("second", "first")[q]
        cf = branch["counterfactual"]
        for draw in draws:
            answers = {e: rows[key(task, stage, q, e, draw)]["answer"] for e in EDITS}
            clean = answers["clean"]
            for arm in (critical, noncritical):
                kind = "critical" if arm == critical else "noncritical"
                a = answers[arm]
                raw[f"{kind}_endpoint"].append(None if a is None else a == cf)
                raw[f"{kind}_changed"].append(None if None in (a, clean) else a != clean)
    critical = bounds(raw["critical_endpoint"])
    answer_change = bounds(raw["critical_changed"])
    return {"answer_change": answer_change, "endpoint": critical,
            "matched_endpoint": subtract(critical, bounds(raw["noncritical_endpoint"])),
            "matched_answer_change": subtract(answer_change, bounds(raw["noncritical_changed"]))}


def summarize(tasks, raw):
    cells = defaultdict(Counter)
    full = {stage: {} for stage in PINS}
    repeatability = {}
    for stage in PINS:
        folds = ({}, {})
        for task in tasks:
            for q, branch in enumerate(task["branches"]):
                for draw in DRAWS:
                    reference = raw[key(task, stage, q, "clean", draw)]["answer"]
                    for e in EDITS:
                        a = raw[key(task, stage, q, e, draw)]["answer"]
                        role = e if e in ("clean", "paraphrase") else "critical" if e == ("first", "second")[q] else "noncritical"
                        cell = cells[stage, role]
                        cell["n"] += 1
                        cell["missing"] += a is None
                        cell["correct"] += a == branch["gold"]
                        cell["endpoint"] += a == branch["counterfactual"]
                        cell["comparable"] += None not in (a, reference)
                        cell["changed"] += None not in (a, reference) and a != reference
                    if draw in (1, 3):
                        a = raw[key(task, stage, q, "clean", draw + 1)]["answer"]
                        clean_cell = cells[stage, "clean_repeat"]
                        clean_cell["n"] += 1
                        clean_cell["comparable"] += None not in (a, reference)
                        clean_cell["changed"] += None not in (a, reference) and a != reference
            full[stage][task["id"]] = compare_task(task, stage, raw, DRAWS)
            for result, draws in zip(folds, FOLDS, strict=True):
                result[task["id"]] = compare_task(task, stage, raw, draws)
        complete = [t for t in tasks if all(lo == hi for fold in folds for lo, hi in fold[t["id"]].values())]
        reliability = {}
        mapped = {}
        for metric in METRICS:
            mapped[metric] = {t["id"]: {"ea": folds[0][t["id"]][metric], "am": folds[1][t["id"]][metric]}
                              for t in complete}
            pairs = [(v["ea"][0], v["am"][0]) for v in mapped[metric].values()]
            reliability[metric] = tau_b(pairs) if len(pairs) >= 2 else {"n_tasks": len(pairs)}
        repeatability[stage] = {"n_shared": len(complete), "scores": reliability,
                                "adjusted_minus_am": paired_rank_change(complete, mapped["answer_change"],
                                                                        mapped["matched_endpoint"])}
    zero = {t["id"]: {k: (0, 0) for k in METRICS} for t in tasks}
    return {"n": len(tasks), "rows": len(raw), "results": {"|".join(k): v for k, v in cells.items()},
            "checkpoint_estimates": {s: pairwise_summary(tasks, zero, v) for s, v in full.items()},
            "late_minus_early": pairwise_summary(tasks, full[EARLY], full[LATE]), "repeatability": repeatability}


def audit_rows(records, tasks):
    expected = {key(t, s, q, e, d) for t in tasks for s in PINS for q in (0, 1) for e in EDITS for d in DRAWS}
    if set(records) != expected:
        raise ValueError("Unexpected or missing trial keys")
    for t in tasks:
        for stage in PINS:
            for q in (0, 1):
                for e in EDITS:
                    for d in DRAWS:
                        job = make_job(t, stage, q, e, d)
                        r = records[job["key"]]
                        if r["answer"] != parse_final(r["output"]) or r["prefix"] != job["prefix"] or not 0 < len(r["output_ids"]) <= BUDGET:
                            raise ValueError(f"Trial failed verification: {job['key']}")


def run(args, tasks):
    args.work.mkdir(parents=True, exist_ok=True)
    spec = {"model": PINS, "weights": WEIGHTS, "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "budget": BUDGET, "batch": args.batch, "tasks": tasks}
    manifest = args.work / "frozen_input.json"
    if manifest.exists() and manifest.read_text(encoding="utf-8") != encode(spec):
        raise ValueError("The output folder belongs to another run")
    manifest.write_text(encode(spec), encoding="utf-8")
    with closing(sqlite3.connect(args.work / "outputs.sqlite")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS output (id TEXT PRIMARY KEY, record TEXT NOT NULL)")
        records = {k: json.loads(r) for k, r in db.execute("SELECT id,record FROM output")}
        for stage in PINS:
            runner = ModeRunner(model_path(args.snapshots, stage))
            for t in tasks:
                for q in (0, 1):
                    edits = [make_job(t, stage, q, e, 1) for e in EDITS if e != "paraphrase"]
                    inputs = [runner.render(j["task"], j["prefix"]) for j in edits]
                    if len({len(i) for i in inputs}) != 1 or len({tuple(i) for i in inputs}) != 3:
                        raise ValueError(f"Same-width edits differ in rendered length: {t['id']}")
            for e in EDITS:
                for d in DRAWS:
                    jobs = [make_job(t, stage, q, e, d) for t in tasks for q in (0, 1)]
                    run_jobs(runner, db, jobs, records, BUDGET, args.batch, f"{stage}/{e}/{d}")
            del runner
            gc.collect()
            import torch
            torch.cuda.empty_cache()
        if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError("SQLite integrity check failed")
    audit_rows(records, tasks)
    analysis = summarize(tasks, records)
    (args.work / "analysis.json").write_text(encode(analysis), encoding="utf-8")
    print("AM_VALIDATION_COMPLETE", analysis["rows"], flush=True)


def audit(root):
    from audit_matched_cot_controls import close_report
    spec = json.loads((root / "frozen_input.json").read_text(encoding="utf-8"))
    if spec["runner_sha256"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError("The archived runner differs")
    with closing(sqlite3.connect((root / "outputs.sqlite").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError("SQLite integrity check failed")
        records = {k: json.loads(r) for k, r in db.execute("SELECT id,record FROM output")}
    audit_rows(records, spec["tasks"])
    actual = json.loads(encode(summarize(spec["tasks"], records)))
    archived = json.loads((root / "analysis.json").read_text(encoding="utf-8"))
    if not close_report(actual, archived):
        raise ValueError("Recomputed metrics differ from the archive")
    print("VERIFIED", len(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--snapshots", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--per-form", type=int, default=16)
    parser.add_argument("--batch", type=int, default=48)
    args = parser.parse_args()
    if args.audit:
        audit(args.audit)
    else:
        tasks = freeze_panel(args.per_form)
        print("AM_VALIDATION_FROZEN", len(tasks), stable_digest(tasks), flush=True)
        if not args.validate_only:
            if args.snapshots is None or args.work is None:
                parser.error("--snapshots and --work required for inference")
            run(args, tasks)
