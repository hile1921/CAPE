"""Recompute the December 4 KBS submission statistics from saved trial records."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "study"))

PAIR_FIELDS = (
    "scorable_pairs", "intended_pairs", "difference_pp",
    "ci95_pp_lower", "ci95_pp_upper", "missing_bounds_pp_lower", "missing_bounds_pp_upper",
)
MODEL_LABELS = {
    "olmo/step_200": "OLMo 200", "olmo/step_1400": "OLMo 1400", "olmo/step_2600": "OLMo 2600",
    "qwen/step-100": "Qwen 100", "qwen/step-900": "Qwen 900", "qwen/step-1700": "Qwen 1700",
    "llama/instruct": "Llama 8B",
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unpack_records(directory):
    manifest = load(ROOT / "data/manifest.json")
    archive = ROOT / "data" / manifest["archive"]
    if digest(archive) != manifest["archive_sha256"]:
        raise ValueError(f"Record archive SHA-256 mismatch: {archive}")
    with zipfile.ZipFile(archive) as zipped:
        entries = manifest["files"]
        if sorted(zipped.namelist()) != sorted(entries):
            raise ValueError("Record archive paths differ from the manifest")
        for name, entry in entries.items():
            relative = PurePosixPath(name)
            if relative.is_absolute() or any(part in ("..", ".") for part in relative.parts) or "\\" in name or ":" in name:
                raise ValueError(f"Invalid record path: {name}")
            target = Path(zipped.extract(name, directory))
            if target.stat().st_size != entry["bytes"] or digest(target) != entry["sha256"]:
                raise ValueError(f"Record file hash or size mismatch: {name}")
    return manifest


def compare_table(actual, expected, title, decimals):
    if set(actual) != set(expected):
        raise ValueError(f"{title} row identifiers differ: {sorted(set(actual) ^ set(expected))}")
    for label, values in expected.items():
        result = actual[label]
        if len(values) != len(result):
            raise ValueError(f"{title} {label} column count differs")
        for i, (a, b) in enumerate(zip(result, values, strict=True), 1):
            if b is None:
                match = a is None
            elif a is None:
                match = False
            else:
                match = abs(a - b) <= 0.5 * 10 ** -decimals + 1e-12
            if not match:
                raise ValueError(f"{title} {label} column {i}: computed {a}, published {b}")
    return len(expected)


def display_row(label, record):
    return {"setting": label, **{field: record[field] for field in PAIR_FIELDS}}


def table1(data, logic, attribution):
    paths = {
        "Single-path calibration": "20261127-informative-cuts/calibration",
        "Single-path formal panel": "20261127-informative-cuts/formal",
        "Source–recipient cross": "20261127-answer-mode-cross/main",
        "Double-object arithmetic": "20261127-matched-cot-controls/olmo/main",
        "Same-template replication": "20261127-method-validation/am/main",
    }
    return [
        *({"panel": name, "source_questions": len(load(data / "artifacts" / path / "frozen_input.json")["tasks"])}
          for name, path in paths.items()),
        {"panel": "ProofWriter", "source_questions": len(logic)},
        {"panel": "ProofWriter attribution", "source_questions": len(attribution)},
    ]


def partition_answer_outcomes(records, groupings):
    outcomes = defaultdict(Counter)
    for row in records:
        answer = row["answer"]
        if answer is None:
            result = "unparsed"
        elif answer == row["expected_after_edit"]:
            result = "endpoint"
        elif answer == row["reference"]:
            result = "reference"
        else:
            result = "other_parsed"
        for columns in groupings:
            key = tuple((c, row[c]) for c in columns)
            for population in ("all_critical", "am_changes") if row["am_change"] else ("all_critical",):
                outcomes[(key, population)][result] += 1
    return [
        {**dict(key), "population": population, "total": sum(counts.values()),
         **{field: counts[field] for field in ("endpoint", "reference", "other_parsed", "unparsed")}}
        for (key, population), counts in outcomes.items()
    ]


def score_selection(data, intersections):
    from cot_informative_cuts import GROUPS, PINS, one_score
    from audit_matched_cot_controls import read_database
    from analyze_checkpoint_cross import paired_rank_change, tau_b

    base = data / "artifacts/20261127-informative-cuts/calibration"
    tasks = load(base / "frozen_input.json")["tasks"]
    answers = read_database(base)
    attribution = read_database(data / "artifacts/20261127-method-validation/attribution/main")
    stages = {}
    for stage in PINS:
        stages[stage] = {}
        for task in tasks:
            item = task["id"]
            left, right = (one_score(task, stage, answers, draws) for draws in GROUPS)
            attr = attribution[f"{stage}|{item}"]
            if left is not None and right is not None and attr["status"] == "ok":
                stages[stage][item] = (left[0] + right[0], left[1] + right[1], attr["score"])

    shared = [task for task in tasks if task["id"] in intersections["all_three"]]
    points, changes = [], []
    for i, j, label in ((0, 1, "EA/AM"), (0, 2, "EA/attribution"), (1, 2, "AM/attribution")):
        different = {}
        def exact_scores(stage):
            return {t["id"]: {"ea": (stages[stage][t["id"]][i],) * 2,
                              "am": (stages[stage][t["id"]][j],) * 2} for t in shared}
        for stage, stage_rows in stages.items():
            separate = [(s[i], s[j]) for s in stage_rows.values()]
            common = [(stage_rows[t["id"]][i], stage_rows[t["id"]][j]) for t in shared]
            different[stage] = tau_b(separate)["tau_b"]
            points.append({"comparison": label, "checkpoint": stage,
                           "checkpoint_n": len(separate), "checkpoint_tau_b": different[stage],
                           "shared_n": len(common), "shared_tau_b": tau_b(common)["tau_b"]})
        early, late = list(stages)[0], list(stages)[-1]
        change = paired_rank_change(shared, exact_scores(early), exact_scores(late))
        changes.append({"comparison": label, "checkpoint_specific_change": different[late] - different[early],
                        "shared_change": change["point"], "shared_n": change["n_tasks"],
                        "ci95_lower": change["paired_bootstrap95"][0], "ci95_upper": change["paired_bootstrap95"][1]})
    return points, changes


def prefix_comparison(data):
    from analyze_checkpoint_cross import EARLY, LATE, read
    from summarize_cross_controls import contrast, summarize

    path = data / "artifacts/20261127-checkpoint-cross/main"
    manifest, records = read(path)
    tasks = manifest["tasks"]
    by_form = defaultdict(list)
    for task in tasks:
        by_form[task["form"]].append(task)
    comparison = summarize(path)["comparisons"]
    estimate_key = "recompute_error_minus_neutral"
    rows = [
        {"comparison": name, "from": EARLY, "to": LATE, **item["late_minus_early"][estimate_key]}
        for name, item in comparison.items()
    ]
    rows.extend({"comparison": name, "from": EARLY, "to": LATE,
                 **contrast(cases, records, "canonical")[estimate_key]} for name, cases in by_form.items())
    return rows


def reproduce(data, output):
    os.environ["CAPE_RECORDS_ROOT"] = str(data)
    import analyze_kbs_proofwriter as proof
    import audit_cape_v3_evidence as audit
    import export_gpt_revision_evidence as detail

    tables = defaultdict(list)
    arithmetic, _ = audit.main_numeric(tables)
    audit.arithmetic_holdout(tables)
    audit.source_recipient_controls(tables)
    print("Recomputed arithmetic pairs and replay controls.", flush=True)

    tasks, case_hash, generations, logic = audit.logic_summary(tables)
    print("Recomputed seven ProofWriter settings and their repeatability.", flush=True)
    intersections = audit.arithmetic_coverage(tables)
    attr, reference = audit.proof_coverage(tables, tasks, case_hash, generations)
    correlation = proof.attribution_panel(proof.subset_for_ea(tasks), generations, attr)
    audit.compare(correlation, reference, "ProofWriter attribution scores and correlations")
    tables["table_1"] = table1(data, tasks, proof.subset_for_ea(tasks))
    tables["table_2"] = [
        *(display_row(f"{'OLMo' if model == 'olmo' else 'Qwen'} {step} / arithmetic", record)
          for (model, step), record in arithmetic.items()),
        display_row("Qwen 1700 / ProofWriter", logic["qwen/step-1700", "mirrored", "continue"]),
    ]
    tables["s14_proofwriter_continuation"] = [
        {**display_row(f"{MODEL_LABELS[model]} / {variant}", record),
         "critical_hits": record["critical_hits"], "noncritical_hits": record["noncritical_hits"]}
        for (model, variant, mode), record in logic.items() if mode == "continue"
    ]

    rank_fields = ("n_tasks", "tau_b")
    for step, measure, fold in (
        ("900", "old_am", None), ("900", "attribution", None),
        ("900", "old_am|attribution", 0), ("900", "old_am|attribution", 1),
        ("1700", "old_am|attribution", 0), ("1700", "old_am|attribution", 1),
        ("1700", "raw_endpoint|attribution", 0), ("1700", "raw_endpoint|attribution", 1),
    ):
        item = correlation["per_checkpoint"][f"qwen/step-{step}"]
        rank = item["measure_repeatability"][measure] if fold is None else item["fold_correlations"][measure][fold]
        tables["s16_rank_agreement"].append({"checkpoint": step, "measure": measure,
            "fold": "between" if fold is None else fold + 1, **{k: rank[k] for k in rank_fields},
            "ci95_lower": rank["interval_95"][0], "ci95_upper": rank["interval_95"][1]})

    tables["s9_cross_cells"], tables["s9_cross_questions"] = detail.cross_grid()
    tables["s9_cross_changes"] = detail.cross_changes(tables["s9_cross_questions"])
    numeric_records, _ = detail.arith_continuations()
    logic_records, _ = detail.proof_continuations(tasks, generations)
    tables["s10_arithmetic_outcomes"] = partition_answer_outcomes(numeric_records, [(), ("checkpoint",)])
    tables["s10_proofwriter_outcomes"] = partition_answer_outcomes(
        logic_records, [(), ("model",), ("construction",), ("model", "construction")])
    tables["s11_arithmetic_classes"] = [
        {"class": label, "count": count} for label, count in Counter(r["class"] for r in numeric_records).items()
    ]
    tables["s11_proofwriter_witnesses"] = [
        {"combination": tags, "count": count}
        for tags, count in Counter(r["verified_events"] for r in logic_records).items()
    ]
    tables["arithmetic_continuations"] = numeric_records
    tables["proofwriter_continuations"] = logic_records
    tables["attribution_records"], tables["attribution_question_coverage"], tables["s12_attribution_gates"] = (
        detail.attribution_rows(tasks, case_hash, generations))
    tables["s13_question_scores"], tables["s13_group_means"], _ = detail.repeated_scores(tasks, generations)
    tables["s13_mean_differences"] = detail.mean_differences(tasks, tables["s13_question_scores"])
    tables["figure_4_rank_points"], tables["figure_4_rank_changes"] = score_selection(data, intersections)
    tables["figure_7_prefix_comparison"] = prefix_comparison(data)

    expected = load(ROOT / "data/published_values.json")
    named_counts = {r["panel"]: [r["source_questions"]] for r in tables["table_1"]}
    published_tables = {
        "Table 1": (named_counts, 0),
        "Table 2": ({r["setting"]: [r[field] for field in PAIR_FIELDS] for r in tables["table_2"]}, 2),
        "Table S14": ({r["setting"]: [r[field] for field in PAIR_FIELDS] +
                       [r["critical_hits"], r["noncritical_hits"]] for r in tables["s14_proofwriter_continuation"]}, 2),
        "Table S8": ({f'{r["model"]}/{r["checkpoint"]}': [r[k] for k in (
            "complete_questions", "am_tau_b", "am_ci95_lower", "am_ci95_upper", "paired_tau_b",
            "paired_ci95_lower", "paired_ci95_upper", "paired_minus_am_tau_b", "difference_ci95_lower",
            "difference_ci95_upper")] for r in tables["rank_repeatability"]}, 3),
        "Table S9a": ({f'{r["source_checkpoint"]}/{r["recipient_checkpoint"]}': [r[k] for k in (
            "intended_pairs", "both_parsed", "joint_target_event", "joint_event_pct_intended",
            "joint_event_pct_both_parsed")] for r in tables["s9_cross_cells"]}, 2),
        "Table S9b": ({f'{r["changed_axis"]}/{r["fixed_checkpoint"]}': [r[k] for k in (
            "shared_questions", "early_events", "late_events", "difference_pp",
            "ci95_pp_lower", "ci95_pp_upper")] for r in tables["s9_cross_changes"]}, 2),
        "Table S16": ({f'{r["checkpoint"]}/{r["measure"]}/{r["fold"]}': [r[k] for k in (
            "n_tasks", "tau_b", "ci95_lower", "ci95_upper")] for r in tables["s16_rank_agreement"]}, 3),
    }
    checks = {name: compare_table(rows, expected["tables"][name], name, places)
              for name, (rows, places) in published_tables.items()}
    checks["Figure 4 EA/AM"] = compare_table(
        {"EA/AM": [tables["figure_4_rank_changes"][0][field] for field in (
            "checkpoint_specific_change", "shared_change", "ci95_lower", "ci95_upper", "shared_n")]},
        expected["figure_4"], "Figure 4 EA/AM", 3)
    checks["Figure 7"] = compare_table(
        {r["comparison"]: [100 * r["mean_complete"]] for r in tables["figure_7_prefix_comparison"]
         if r["comparison"] in expected["figure_7"]}, expected["figure_7"], "Figure 7", 2)

    summary = {"submission_sha256": expected["submission_sha256"], "published_rows_checked": checks,
               "reconstructed_rows": {name: len(rows) for name, rows in tables.items()}}
    audit.write_tables(output, tables, summary)
    detail.write_json(output, "recorded_cases.json", detail.case_records(tasks, generations))
    print(f"Completed the offline replay. Checks and CSV files: {output}", flush=True)
    print(json.dumps(checks, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "reproduced", help="Destination for CSV and verification outputs")
    args = parser.parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("--out must be a new or empty directory")
    with tempfile.TemporaryDirectory(prefix="cape-cot-records-") as temp:
        data = Path(temp)
        manifest = unpack_records(data)
        print(f"Verified {len(manifest['files'])} archived files.", flush=True)
        reproduce(data, args.out)


if __name__ == "__main__":
    main()
