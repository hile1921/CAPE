"""Run post-hoc common-question and correct-replay checks on the archived crossover."""

import argparse
from collections import Counter
from pathlib import Path

from analyze_checkpoint_cross import AM, ARMS, indicators, pairwise_summary, read, stage_order
from checkpoint_cross import EARLY, LATE, encode


def signals(task, records, source, stage):
    key = task["id"]
    cell = {arm: records[key, source, stage, arm] for arm in ARMS}
    measures = indicators(task, cell)
    a0, a1 = measures["am"]
    b0, b1 = measures["neutral_change"]
    measures["am_minus_neutral_change"] = (a0 - b1, a1 - b0)
    return measures


def contrast(tasks, records, source):
    early = {t["id"]: signals(t, records, EARLY if source == "native" else source, EARLY) for t in tasks}
    late = {t["id"]: signals(t, records, LATE if source == "native" else source, LATE) for t in tasks}
    return pairwise_summary(tasks, early, late)


def summarize(work):
    manifest, rows = read(work)
    stages = stage_order(manifest)
    tasks = manifest["tasks"]
    matched = [t for t in tasks if all((t["id"], s, s, "reinsert") in rows for s in stages)]
    correct_controls = [t for t in tasks if all(
        rows[t["id"], "canonical", stage, arm]["answer"] == t["gold"]
        for stage in (EARLY, LATE) for arm in ("reinsert", "neutral")
    )]
    cohorts = {
        "canonical_all": (tasks, "canonical"),
        "canonical_same_task_as_native": (matched, "canonical"),
        "native_matched": (matched, "native"),
        "canonical_early_and_late_correct_controls": (correct_controls, "canonical"),
    }
    output = {"status": "post_hoc", "comparisons": {
        name: {"n_tasks": len(selected), "family_counts": Counter(t["family"] for t in selected),
               "late_minus_early": contrast(selected, rows, source)}
        for name, (selected, source) in cohorts.items()
    }, "natural_all_cells_am_events": Counter(
        rows[t["id"], source, stage, arm]["event"]
        for t in matched for source in stages for stage in stages for arm in AM
    )}
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(encode(summarize(args.work)), encoding="utf-8")
