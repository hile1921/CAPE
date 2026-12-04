"""Independently reconstruct the archived prompt matrix and both budget outcomes."""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import sqlite3

from analyze_checkpoint_cross import paired_rank_change, pairwise_summary, tau_b
import matched_cot_controls as experiment
from checkpoint_cross import encode, parse_final


def close_report(actual, expected):
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(close_report(actual[k], expected[k]) for k in actual)
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(close_report(a, b) for a, b in zip(actual, expected))
    if isinstance(actual, float) and isinstance(expected, float):
        return math.isclose(actual, expected, abs_tol=1e-12, rel_tol=0)
    return actual == expected


def late_matched_effects(tasks, rows):
    """Use each observed trial once after algebraically canceling the shared controls."""
    effects = {}
    zero = {t["id"]: {"effect": (0, 0)} for t in tasks}
    for stage in experiment.PINS:
        for cue in (False, True):
            for budget in ("16", "160"):
                cohort = {}
                for task in tasks:
                    terms = []
                    for query, branch in enumerate(task["branches"]):
                        for edit, sign in ((("first", "second")[query], 1), (("second", "first")[query], -1)):
                            key = experiment.make_job(task, stage, query, "late", edit, cue)["key"]
                            answer = rows[key]["answers"][budget]
                            point = sign * (answer == branch["counterfactual"])
                            terms.append((min(0, sign), max(0, sign)) if answer is None else (point, point))
                    cohort[task["id"]] = {"effect": tuple(sum(x[i] for x in terms) / 2 for i in (0, 1))}
                effects[stage, str(int(cue)), budget] = cohort
    estimates = {"|".join(k): pairwise_summary(tasks, zero, values)["effect"] for k, values in effects.items()}
    for cue in ("0", "1"):
        for budget in ("16", "160"):
            estimates[f"late_minus_early|{cue}|{budget}"] = pairwise_summary(
                tasks, effects[experiment.EARLY, cue, budget], effects[experiment.LATE, cue, budget])["effect"]
    for stage in experiment.PINS:
        for budget in ("16", "160"):
            estimates[f"cue_change|{stage}|{budget}"] = pairwise_summary(
                tasks, effects[stage, "0", budget], effects[stage, "1", budget])["effect"]
        for cue in ("0", "1"):
            estimates[f"budget_change|{stage}|{cue}"] = pairwise_summary(
                tasks, effects[stage, cue, "16"], effects[stage, cue, "160"])["effect"]
    return estimates


def read_database(root):
    with closing(sqlite3.connect((root / "outputs.sqlite").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError(f"Corrupted SQLite archive: {root}")
        return {key: json.loads(record) for key, record in db.execute("SELECT id,record FROM output")}


def check_ability(root, manifest, original, source):
    from matched_cot_ability import ARMS, BUDGET, jobs_for

    spec = json.loads((root / "frozen_input.json").read_text(encoding="utf-8"))
    if (spec["parent_input"] != experiment.stable_digest(manifest)
            or spec["source_sha256"] != hashlib.sha256((source / "matched_cot_ability.py").read_bytes()).hexdigest()):
        raise ValueError("Long-budget baseline has different inputs or code")
    rows = read_database(root)
    expected = set()
    attempt = {stage: {} for stage in experiment.PINS}
    totals = {}
    for stage in experiment.PINS:
        for arm in ARMS:
            stats = Counter()
            for job in jobs_for(manifest["tasks"], stage, arm):
                key = job["key"]
                expected.add(key)
                row = rows[key]
                ans = parse_final(row["output"])
                if ans != row["answer"] or row["prefix"] or not 0 < len(row["output_ids"]) <= BUDGET:
                    raise ValueError(f"Invalid long-budget row: {key}")
                stats["total"] += 1
                stats["missing"] += ans is None
                stats["correct"] += ans == job["gold"]
                stats["length_stop"] += row["finish"] == "length"
                if arm == "same_prompt":
                    task, _, q, _ = key.split("|")
                    earlier = original[f"{task}|{stage}|{q}|none|clean|0"]
                    if earlier["input_sha256"] != row["input_sha256"]:
                        raise ValueError(f"Input changed in the budget comparison: {key}")
                    stats["shared_generation_prefix"] += earlier["output_ids"] == row["output_ids"][:160]
                    attempt[stage][task, q] = ans
            totals[f"{stage}/{arm}"] = stats
    if set(rows) != expected:
        raise ValueError("Wrong long-budget baseline request matrix")
    projected = {key: {k: v for k, v in counts.items() if k != "shared_generation_prefix"} for key, counts in totals.items()}
    if projected != json.loads((root / "analysis.json").read_text(encoding="utf-8"))["arms"]:
        raise ValueError("Long-budget summaries differ from original rows")
    return totals, attempt


def inspect(root, ability=None):
    manifest = json.loads((root / "frozen_input.json").read_text(encoding="utf-8"))
    source = Path(__file__).parent
    for name, digest in manifest["code_sha256"].items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Experiment code digest does not match the archive: {name}")
    tasks = manifest["tasks"]
    experiment.PINS = dict(sorted(manifest["pins"].items(), key=lambda item: int(item[0][5:])))
    experiment.EARLY, _, experiment.LATE = experiment.PINS
    rows = read_database(root)
    totals, extended_ref = check_ability(ability, manifest, rows, source) if ability else (None, None)
    seen = set()
    resolution = {}
    complete_scores = {}
    for stage in experiment.PINS:
        conditions = experiment.jobs_at_stage(tasks, stage)
        for (cut, edit, cue), jobs in conditions.items():
            for index, job in enumerate(jobs):
                key = job["key"]
                row = rows[key]
                seen.add(key)
                if row["prefix"] != job["prefix"] or not 0 < len(row["output_ids"]) <= 160:
                    raise ValueError(f"Archived row differs from the frozen protocol: {key}")
                if not row["output"].startswith(row["short_output"].rstrip("\ufffd")) or (
                    row["answers"] != {"16": experiment.final_value(row["short_output"], cue),
                                       "160": experiment.final_value(row["output"], cue)}
                ):
                    raise ValueError(f"Answer extraction differs: {key}")
                clean = rows[conditions[cut, "clean", cue][index]["key"]]
                if row["input_tokens"] != clean["input_tokens"]:
                    raise ValueError(f"Token length differs across paired edits: {key}")
        pairs = []
        am_scores = Counter()
        complete_scores[stage] = {}
        for task in tasks:
            outcomes = []
            for q, edit in enumerate(("first", "second")):
                def answer(cut, kind, cue, budget):
                    key = experiment.make_job(task, stage, q, cut, kind, cue)["key"]
                    return rows[key]["answers"][budget]

                reference = answer("none", "clean", False, "160")
                if extended_ref is not None:
                    reference = extended_ref[stage][task["id"], str(q)]
                early_answers = [answer(cut, "clean", True, "16") for cut in ("early", "middle", "late")]
                am_values = [answer("late", arm, False, "160") for arm in ("clean", edit)]
                outcomes.append((reference, early_answers, am_values))
            if all(None not in a for _, _, a in outcomes):
                am_score = sum(a[0] != a[1] for _, _, a in outcomes)
                am_scores[am_score] += 1
                if all(r is not None and None not in early for r, early, _ in outcomes):
                    ea_score = sum(v != r for r, early, _ in outcomes for v in early)
                    pairs.append((ea_score, am_score))
                    complete_scores[stage][task["id"]] = {"ea": (ea_score, ea_score), "am": (am_score, am_score)}
        resolution[stage] = {"am_change_count_out_of_two": am_scores,
                             "rank_resolution": tau_b(pairs) if len(pairs) >= 2 else {"n_tasks": len(pairs)}}
    if set(rows) != seen:
        raise ValueError("Unexpected trials in archive")
    calculated = json.loads(encode(experiment.analyze(tasks, rows)))
    expected = json.loads((root / "analysis.json").read_text(encoding="utf-8"))
    if not close_report(calculated, expected):
        raise ValueError("Archived statistics differ from recomputation")
    report = {"verified_rows": len(seen), "resolution": resolution,
              "late_with_exact_shared_control_cancellation": late_matched_effects(tasks, rows)}
    if ability:
        first, last = complete_scores[experiment.EARLY], complete_scores[experiment.LATE]
        common = [task for task in tasks if task["id"] in first.keys() & last.keys()]
        report["ability"] = totals
        report["long_budget_common_pair_rank_change"] = paired_rank_change(common, first, last)
    filename = "local_audit_with_long_baseline.json" if ability else "local_audit.json"
    (root / filename).write_text(encode(report), encoding="utf-8")
    print(encode({k: v for k, v in report.items() if k != "late_with_exact_shared_control_cancellation"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_dir", type=Path)
    parser.add_argument("--ability", type=Path)
    args = parser.parse_args()
    inspect(args.archive_dir, args.ability)
