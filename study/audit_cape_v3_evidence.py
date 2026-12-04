"""Recompute the CAPE-CoT v3 audit tables from the frozen local archives."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
from functools import partial
import json
import math
import os
from pathlib import Path
import random
import re
import sqlite3

import numpy as np

import analyze_kbs_proofwriter as pw
import answer_mode_cross as sessions
from analyze_checkpoint_cross import pairwise_summary
from audit_matched_cot_controls import close_report, read_database
import cot_informative_cuts as cuts
import matched_cot_controls as numeric
from prepare_kbs_proofwriter import closure, negate, proof
from run_kbs_proofwriter import NEW_TOKENS, sha256, subset_for_ea
import validate_am_scoring as holdout


ROOT = Path(os.environ.get("CAPE_RECORDS_ROOT", Path(__file__).resolve().parents[1]))
ARTIFACTS = ROOT / "artifacts"
V3 = ROOT / "CAPE-CoT_KBS_Revised_v3"
PROOF = ARTIFACTS / "20261128-kbs-proofwriter"
NUMERIC = ARTIFACTS / "20261127-matched-cot-controls"
VALIDATION = ARTIFACTS / "20261127-method-validation"
MATCHED = "double_object"
HELD_OUT = "double_object_heldout"
LOGIC = "proofwriter"
CELL_NAMES = ("both_miss", "noncritical_only", "critical_only", "both_hit")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(test, detail):
    if not test:
        raise ValueError(detail)


def compare(actual, archive, detail):
    check(close_report(actual, archive), f"{detail}: {actual!r} differs from {archive!r}")


def config(panel, model, construction, protocol, budget):
    family, step = model.split("/")
    return {"panel": panel, "model": family, "checkpoint": step,
            "construction": construction, "protocol": protocol, "max_new_tokens": budget}


def interval_fields(bounds, stem, scale=100):
    return {stem + "_lower": scale * bounds[0], stem + "_upper": scale * bounds[1]} if bounds else {}


def pair(task, query, draw, target, a, b, first_tokens, second_tokens):
    return {"item": task["id"], "query": query, "draw": draw, "target": target,
            "critical_answer": a, "noncritical_answer": b, "critical_input_tokens": first_tokens,
            "noncritical_input_tokens": second_tokens}


def both_parsed(row):
    return row["critical_answer"] is not None and row["noncritical_answer"] is not None


def equal_length(row):
    return row["critical_input_tokens"] == row["noncritical_input_tokens"]


def four_counts(meta, groups, *, require_whole_item):
    cells = [0, 0, 0, 0]
    n_scorable = n_items = n_parsed = n_equal = n_pairs = 0
    raw = []
    for group in groups.values():
        complete = all(map(both_parsed, group))
        selected = 0
        for row in group:
            parsed = both_parsed(row)
            scored = parsed and (complete or not require_whole_item)
            n_pairs += 1
            n_equal += equal_length(row)
            n_parsed += parsed
            n_scorable += scored
            selected += scored
            c = int(row["critical_answer"] == row["target"])
            s = int(row["noncritical_answer"] == row["target"])
            if scored:
                cells[2 * c + s] += 1
            raw.append({**meta, **row, "both_parsed": int(parsed), "included": int(scored),
                        "critical_hit": c if row["critical_answer"] is not None else None,
                        "noncritical_hit": s if row["noncritical_answer"] is not None else None})
        n_items += selected > 0
    miss, sham, critical, hit = cells
    c_hits, s_hits = critical + hit, sham + hit
    check(sum(cells) == n_scorable, f"Four-cell counts do not sum in {meta}")
    return ({**meta, "intended_questions": len(groups), "intended_pairs": n_pairs,
             "both_parsed_pairs": n_parsed, "scorable_questions": n_items, "scorable_pairs": n_scorable,
             **dict(zip(CELL_NAMES, cells, strict=True)), "critical_hits": c_hits, "noncritical_hits": s_hits,
             "critical_hit_pct": 100 * c_hits / n_scorable if n_scorable else None,
             "noncritical_hit_pct": 100 * s_hits / n_scorable if n_scorable else None,
             "difference_pp": 100 * (critical - sham) / n_scorable if n_scorable else None,
             "exact_input_token_length_pairs": n_equal}, raw)


def arithmetic_arm_pair(task, query, draw, key, rows, answer):
    c, n = (rows[key(task, query, arm, draw)] for arm in (("first", "second")[query],
                                                        ("second", "first")[query]))
    return pair(task, query, draw, task["branches"][query]["counterfactual"],
                answer(c), answer(n), c["input_tokens"], n["input_tokens"])


def arithmetic_bounds(groups):
    per_item = {}
    for item, group in groups.items():
        low = high = 0
        for row in group:
            a, b = row["critical_answer"], row["noncritical_answer"]
            delta = int(a == row["target"]) - int(b == row["target"])
            low += delta - int(b is None)
            high += delta + int(a is None)
        per_item[item] = {"effect": (low / len(group), high / len(group))}
    return per_item


def arithmetic_estimate(tasks, group_bounds, before=None):
    if not tasks:
        return {"n": 0, "n_complete": 0, "mean_complete": None}
    if before is None:
        before = {task["id"]: {"effect": (0, 0)} for task in tasks}
    return pairwise_summary(tasks, before, group_bounds)["effect"]


def check_numeric_estimate(summary, estimate, draws_per_item):
    check(summary["scorable_pairs"] == estimate["n_complete"] * draws_per_item, summary)
    value = estimate["mean_complete"]
    compare(summary["difference_pp"], None if value is None else 100 * value, summary)


def numeric_audit(tasks):
    ledger = {}
    for task in tasks:
        for q, branch in enumerate(task["branches"]):
            numeric_state = branch["a"] * branch["b"]
            state = branch["state"]
            formula = partial(numeric.endpoint, c=branch["c"], d=branch["d"], rule=tuple(task["rule"]))
            other = task["branches"][1 - q]
            control_preserves = state == numeric_state and formula(state) == branch["gold"]
            target_valid = (formula(branch["edited"]) == branch["counterfactual"]
                            and branch["gold"] != branch["counterfactual"])
            matched = branch["edited"] - state == other["edited"] - other["state"]
            ledger[task["id"], q] = (control_preserves, target_valid, matched)
    return ledger


def proof_audit(tasks):
    ledger = {}
    for task in tasks:
        facts = {tuple(atom) for atom in task["facts"]}
        rules = [(tag, tuple(map(tuple, antecedents)), tuple(head))
                 for tag, antecedents, head in task["ground_rules"]]
        goal = tuple(task["choices"][task["reference"]])
        opposite = negate(goal)
        c, n = tuple(task["critical"]), tuple(task["noncritical"])
        orig = closure(facts, rules)
        control = closure(facts | {negate(n)}, rules, block=n)
        crit = closure(facts | {negate(c)}, rules, block=c)
        target = task["choices"][task["counterfactual"]]
        control_preserves = goal in orig and opposite not in orig and goal in control and opposite not in control
        if task["variant"] == "native":
            target_valid = target is None and goal not in crit and opposite not in crit
        else:
            target_valid = (tuple(target) == opposite and goal not in crit and opposite in crit
                            and crit[opposite][1] == task["mirror_rule"])
        proof_atoms = {atom for _, atom in proof(goal, orig)} if goal in orig else set()
        matched = (c in proof_atoms and n not in proof_atoms and c in orig and n in orig and
                   c[1] == n[1] and c[3] == n[3] and c != n)
        ledger[task["id"], None] = (control_preserves, target_valid, matched)
    return ledger


def match_counts(summary, groups, ledger):
    all_keys = [(row["item"], row["query"]) for group in groups.values() for row in group]
    derivable, valid_target, matched = map(sum, zip(*(ledger[key] for key in all_keys), strict=True))
    return {**{k: summary[k] for k in ("panel", "model", "checkpoint", "construction", "protocol",
                                        "max_new_tokens", "intended_questions", "intended_pairs")},
            "unique_edit_pairs": len(set(all_keys)), "derivability_pass": derivable,
            "derivability_fail": len(all_keys) - derivable, "predicted_target_pass": valid_target,
            "design_match_pass": matched, "exact_input_token_length_pairs": summary["exact_input_token_length_pairs"],
            "human_audited_n": 0, "human_match_agree": None}


def write_config(tables, meta, groups, ledger, estimate, *, arithmetic=False):
    summary, raw = four_counts(meta, groups, require_whole_item=arithmetic)
    value_key, ci_key, bounds_key = (("mean_complete", "paired_complete_bootstrap95", "finite_task_missing_bounds")
                                     if arithmetic else ("mean_defined", "interval_95", "missing_bounds"))
    value = estimate.get(value_key)
    compare(summary["difference_pp"], None if value is None else 100 * value, meta)
    summary.update(interval_fields(estimate.get(ci_key), "ci95_pp"))
    summary.update(interval_fields(estimate.get(bounds_key), "missing_bounds_pp"))
    tables["B7_four_cell_counts"].append(summary)
    tables["B7_pair_records"].extend(raw)
    tables["B1_matching_audit"].append(match_counts(summary, groups, ledger))
    return summary


def numeric_sensitivity(meta, tasks, groups, summary):
    selected = [task for task in tasks if all(map(equal_length, groups[task["id"]]))]
    value = arithmetic_estimate(selected, arithmetic_bounds({task["id"]: groups[task["id"]] for task in selected}))
    return {**meta, "full_intended_pairs": summary["intended_pairs"],
            "full_scorable_pairs": summary["scorable_pairs"], "full_difference_pp": summary["difference_pp"],
            "token_matched_questions": value["n"],
            "token_matched_intended_pairs": len(next(iter(groups.values()))) * value["n"],
            "token_matched_scorable_pairs": len(next(iter(groups.values()))) * value["n_complete"],
            "token_matched_difference_pp": 100 * value["mean_complete"] if value["mean_complete"] is not None else None,
            **interval_fields(value.get("paired_complete_bootstrap95"), "token_matched_ci95_pp"),
            **interval_fields(value.get("finite_task_missing_bounds"), "token_matched_missing_bounds_pp")}


def main_numeric(tables):
    tasks_by_family = {}
    baselines = {}
    for family in ("olmo", "qwen"):
        base = NUMERIC / family / "main"
        frozen = load(base / "frozen_input.json")
        tasks = tasks_by_family[family] = frozen["tasks"]
        raw = read_database(base)
        for key, record in raw.items():
            cue = key.rsplit("|", 1)[1] == "1"
            for budget, field in (("16", "short_output"), ("160", "output")):
                check(numeric.final_value(record[field], cue) == record["answers"][budget],
                      f"Archived arithmetic answer differs from its completion: {key}/{budget}")
        archive = load(base / "local_audit.json")["late_with_exact_shared_control_cancellation"]
        ledger = numeric_audit(tasks)
        for step in sorted(frozen["pins"], key=lambda s: int(s[5:])):
            for budget in (16, 160):
                arms = []
                estimates = []
                for cue in (False, True):
                    def key(task, q, arm, _draw):
                        return numeric.make_job(task, step, q, "late", arm, cue)["key"]

                    groups = {task["id"]: [arithmetic_arm_pair(task, q, 0, key, raw,
                                                              lambda row: row["answers"][str(budget)])
                                            for q in (0, 1)] for task in tasks}
                    meta = config(MATCHED, f"{family}/{step}", "late_cut", "cued" if cue else "uncued", budget)
                    arm = arithmetic_bounds(groups)
                    point = arithmetic_estimate(tasks, arm)
                    compare(point, archive[f"{step}|{int(cue)}|{budget}"], meta)
                    summary = write_config(tables, meta, groups, ledger, point, arithmetic=True)
                    check_numeric_estimate(summary, point, 2)
                    tables["equal_token_length"].append(numeric_sensitivity(meta, tasks, groups, summary))
                    arms.append(arm)
                    estimates.append(point)
                    if budget == 160 and not cue:
                        baselines[family, int(step[5:])] = summary
                if budget == 160:
                    a, b = estimates
                    direct = arithmetic_estimate(tasks, arms[1], arms[0])
                    compare(direct, archive[f"cue_change|{step}|160"], f"{step} 160 cue minus uncued")
                    cue_summary = {"model": family, "checkpoint": step, "max_new_tokens": budget,
                                   "intended_questions": len(tasks)}
                    for label, result in zip(("uncued", "cued", "cued_minus_uncued_common"), (a, b, direct), strict=True):
                        cue_summary.update({f"{label}_questions": result["n_complete"],
                                            f"{label}_difference_pp": 100 * result["mean_complete"],
                                            **interval_fields(result["paired_complete_bootstrap95"], f"{label}_ci95_pp"),
                                            **interval_fields(result["finite_task_missing_bounds"], f"{label}_bounds_pp")})
                    tables["answer_cue_160_tokens"].append(cue_summary)
    check(tasks_by_family["olmo"] == tasks_by_family["qwen"], "Arithmetic trajectories use different items")
    tables["qwen_early_arithmetic"].append(baselines["qwen", 100])
    return baselines, tasks_by_family["olmo"]


def control_rates(meta, control, tasks, observations, archived=None):
    matrix = np.zeros((len(tasks), 5), dtype=int)
    for i, task in enumerate(tasks):
        for a, b in observations[task["id"]]:
            if None in (a, b):
                matrix[i] += (0, 0, 0, 1, 1)
            else:
                change = int(a != b)
                matrix[i] += (change, 1, change, change, 1)
    strata_tasks = [dict(task, variant=meta["panel"], stratum=task["form"]) for task in tasks]
    estimate = pw.estimate(strata_tasks, matrix)
    if archived is not None:
        compare(estimate, archived, f"{meta} {control}")
    return agreement_fields(meta, control, estimate, int(matrix[:, 0].sum()))


def agreement_fields(meta, control, change, disagree=None):
    n = change["n_defined"]
    value = change["mean_defined"]
    ci = change.get("interval_95")
    bounds = change["missing_bounds"]
    if disagree is None and n:
        disagree = round(n * value)
    return {**meta, "control": control, "intended_pairs": change["n_pairs"], "scorable_pairs": n,
            "agree": n - disagree if n else 0, "disagree": disagree if n else 0,
            "answer_agreement_pct": 100 * (1 - value) if value is not None else None,
            **interval_fields([1 - ci[1], 1 - ci[0]] if ci else None, "agreement_ci95_pct"),
            **interval_fields([1 - bounds[1], 1 - bounds[0]], "agreement_missing_bounds_pct")}


def arithmetic_holdout(tables):
    base = VALIDATION / "am/main"
    tasks = load(base / "frozen_input.json")["tasks"]
    raw = read_database(base)
    archive = load(base / "analysis.json")
    ledger = numeric_audit(tasks)
    for step in holdout.PINS:
        key = lambda task, q, arm, draw: holdout.key(task, step, q, arm, draw)
        groups = {task["id"]: [arithmetic_arm_pair(task, q, draw, key, raw, lambda row: row["answer"])
                                for q in (0, 1) for draw in holdout.DRAWS] for task in tasks}
        meta = config(HELD_OUT, f"olmo/{step}", "late_cut", "uncued", holdout.BUDGET)
        point = arithmetic_estimate(tasks, arithmetic_bounds(groups))
        compare(point, archive["checkpoint_estimates"][step]["matched_endpoint"], meta)
        summary = write_config(tables, meta, groups, ledger, point, arithmetic=True)
        check_numeric_estimate(summary, point, 2 * len(holdout.DRAWS))
        tables["equal_token_length"].append(numeric_sensitivity(meta, tasks, groups, summary))
        for label, arm, matches in (("meaning_preserving_paraphrase", "paraphrase", [(d, d) for d in holdout.DRAWS]),
                                    ("unedited_replay", "clean", [(1, 2), (3, 4)])):
            observations = {task["id"]: [(raw[key(task, q, "clean", d1)]["answer"],
                                          raw[key(task, q, arm, d2)]["answer"])
                                         for q in (0, 1) for d1, d2 in matches] for task in tasks}
            result = control_rates(meta, label, tasks, observations)
            old = archive["results"][f"{step}|{'clean_repeat' if arm == 'clean' else arm}"]
            compare([result["intended_pairs"], result["scorable_pairs"], result["disagree"]],
                    [old["n"], old["comparable"], old.get("changed", 0)], f"{meta} {label}")
            tables["replay_and_paraphrase"].append(result)


def source_recipient_controls(tables):
    base = ARTIFACTS / "20261127-answer-mode-cross/main"
    tasks = load(base / "frozen_input.json")["tasks"]
    raw = read_database(base)
    for recipient in sessions.PINS:
        for source in sessions.PINS:
            for protocol, budget in sessions.MODES.items():
                controls = [("meaning_preserving_paraphrase", "original", 0, "paraphrase", 0)]
                if protocol == "continue":
                    controls.append(("unedited_replay", "original", 1, "original", 2))
                meta = {**config("source_recipient", f"olmo/{recipient}", "natural_prefix", protocol, budget),
                        "source_checkpoint": source}
                for label, arm1, draw1, arm2, draw2 in controls:
                    def answer(task, arm, draw):
                        key = sessions.make_case(task, source, recipient, arm, protocol, draw)["key"]
                        return raw[key]["answer"]

                    observations = {task["id"]: [(answer(task, arm1, draw1), answer(task, arm2, draw2))]
                                    for task in tasks}
                    tables["replay_and_paraphrase"].append(control_rates(meta, label, tasks, observations))


def logic_summary(tables):
    cases = PROOF / "cases-test.json"
    digest = sha256(cases)
    check(digest == sha256(PROOF / "raw/cases-test.json"), "ProofWriter case manifests differ")
    tasks = load(cases)["tasks"]
    ledger = proof_audit(tasks)
    raw = pw.read_outputs(PROOF / "raw/formal", digest, tasks)
    archive = load(PROOF / "proofwriter_analysis.json")["models"]
    check(set(raw) == set(archive) == set(pw.MODELS), "Missing ProofWriter configurations")
    panels = {variant: [t for t in tasks if t["variant"] == variant] for variant in ("native", "mirrored")}
    main = {}
    effects = pw.EFFECTS["paired_counterfactual"]
    for model in pw.MODELS:
        rows = raw[model]
        for variant, selection in panels.items():
            for mode, budget in NEW_TOKENS.items():
                meta = config(LOGIC, model, variant, mode, budget)
                groups = logic_pairs(selection, rows, mode)
                arch = archive[model]["effects"][variant][mode]
                point = pw.estimate(selection, pw.effect_matrix(selection, rows, mode, effects))
                compare(point, arch["paired_counterfactual"], meta)
                summary = write_config(tables, meta, groups, ledger, point)
                check(summary["scorable_pairs"] == point["n_defined"], meta)
                main[model, variant, mode] = summary
                strict = pw.estimate(selection, pw.effect_matrix(selection, rows, mode, effects, strict_length=True))
                compare(strict, arch["exact_length_paired"], f"{meta} equal tokens")
                check(strict["n_pairs"] == summary["exact_input_token_length_pairs"], meta)
                tables["equal_token_length"].append({**meta, "full_intended_pairs": summary["intended_pairs"],
                    "full_scorable_pairs": summary["scorable_pairs"], "full_difference_pp": summary["difference_pp"],
                    "token_matched_questions": strict.get("n_tasks", 0),
                    "token_matched_intended_pairs": strict["n_pairs"],
                    "token_matched_scorable_pairs": strict.get("n_defined", 0),
                    "token_matched_difference_pp": 100 * strict["mean_defined"] if strict.get("mean_defined") is not None else None,
                    **interval_fields(strict.get("interval_95"), "token_matched_ci95_pp"),
                    **interval_fields(strict.get("missing_bounds"), "token_matched_missing_bounds_pp")})
                for label, key, est in (
                    ("unedited_replay", "repeated_original_change", pw.repeat_original(selection, mode, rows)),
                    ("meaning_preserving_paraphrase", "paraphrase_answer_change", pw.estimate(
                        selection, pw.effect_matrix(selection, rows, mode, pw.EFFECTS["paraphrase_answer_change"]))),
                ):
                    compare(est, arch[key], f"{meta} {label}")
                    tables["replay_and_paraphrase"].append(agreement_fields(meta, label, est))
        rank = pw.rank_panel(tasks, rows, 1)
        compare(rank, archive[model]["repeatability"], f"{model} rank repeatability")
        am, paired, change = (rank[key] for key in ("am", "paired_endpoint", "paired_minus_am"))
        tables["rank_repeatability"].append({**config(LOGIC, model, "both", "continue", 384),
            "complete_questions": am["n_tasks"], "am_tau_b": am["tau_b"],
            "paired_tau_b": paired["tau_b"], "paired_minus_am_tau_b": change["delta_tau_b"],
            **interval_fields(am.get("interval_95"), "am_ci95", scale=1),
            **interval_fields(paired.get("interval_95"), "paired_ci95", scale=1),
            **interval_fields(change.get("interval_95"), "difference_ci95", scale=1)})
    add_readout(tables, raw["llama/instruct"], panels, ledger)
    return tasks, digest, raw, main


def logic_pairs(tasks, rows, mode):
    groups = {}
    for task in tasks:
        item = task["id"]
        pairs = []
        for d in range(pw.DRAWS[mode]):
            c = rows[item, mode, "critical", d]
            n = rows[item, mode, "noncritical", d]
            pairs.append(pair(task, None, d, task["counterfactual"], c["answer"], n["answer"],
                              c["input_tokens"], n["input_tokens"]))
        groups[item] = pairs
    return groups


def add_readout(tables, rows, subsets, ledger):
    file = PROOF / "supplements/llama-readout.sqlite"
    reference = load(PROOF / "proofwriter_llama_readout.json")
    with closing(sqlite3.connect(file.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        manifest = json.loads(db.execute("SELECT json FROM manifest").fetchone()[0])
        check(manifest["source_sha256"] == sha256(PROOF / "raw/formal/llama-instruct.sqlite"), "Readout source mismatch")
        check(manifest["cases_sha256"] == sha256(PROOF / "cases-test.json"), "Readout cases mismatch")
        revised = {}
        for item, arm, draw, answer, old, tokens in db.execute(
                "SELECT item,arm,draw,answer,original_answer,n_context FROM readout"):
            key = item, "continue", arm, draw
            check(rows[key]["answer"] == old, f"Readout answers differ from source at {key}")
            revised[key] = {"answer": answer, "input_tokens": tokens}
    check(len(revised) == reference["n_outputs"], "Readout count differs from archive")
    for variant, tasks in subsets.items():
        meta = config(LOGIC, "llama/instruct", variant, "continuation_readout", None)
        effect = pw.EFFECTS["paired_counterfactual"]
        est = pw.estimate(tasks, pw.effect_matrix(tasks, revised, "continue", effect))
        compare(est, reference["effects"][variant]["paired_counterfactual"], meta)
        write_config(tables, meta, logic_pairs(tasks, revised, "continue"), ledger, est)
        matrix = np.zeros((len(tasks), 3, 5), dtype=int)
        for i, task in enumerate(tasks):
            for draw in range(pw.DRAWS["continue"]):
                before, known, *_ = pw.effect_one(task, "continue", draw, rows, effect)
                if known:
                    after, both_known, *_ = pw.effect_one(task, "continue", draw, revised, effect)
                    check(both_known, f"Missing readout for {task['id']}, draw {draw}")
                    for col, value in enumerate((before, after, after - before)):
                        matrix[i, col] += (value, 1, value, value, 1)
        record = {**meta, "same_pairs": int(matrix[:, 0, 1].sum()),
                  "same_questions": int(np.count_nonzero(matrix[:, 0, 1]))}
        for col, label in enumerate(("original", "readout", "readout_minus_original")):
            result = pw.estimate(tasks, matrix[:, col])
            record[f"{label}_difference_pp"] = 100 * result["mean_defined"]
            record.update(interval_fields(result["interval_95"], f"{label}_ci95_pp"))
        tables["llama_readout_common_pairs"].append(record)

def coverage_fields(tables, panel, model, step, expected, folds, joint, target_status=None):
    full = {}
    for name, (parseable, complete) in folds.items():
        present = set.union(*parseable)
        full[name] = set.intersection(*complete)
        row = {"panel": panel, "model": model, "checkpoint": step, "measure": name,
               "intended": expected, "parseable": len(present), "complete": len(full[name]),
               "complete_group_1": len(complete[0]), "complete_group_2": len(complete[1]) if len(complete) == 2 else None}
        if name == "attribution":
            row.update({"intended_target_records": sum(target_status.values()),
                        "target_missing_records": target_status["target_missing"],
                        "successful_attribution_records": target_status["ok"],
                        "other_unresolved_attribution_records": sum(target_status.values()) -
                        target_status["target_missing"] - target_status["ok"]})
        tables["B2_coverage_funnel"].append(row)
    full["ea_and_am"] = full["ea"] & full["am"]
    full["all_three"] = joint
    intersection_row(tables, panel, model, step, expected, full)
    return full


def intersection_row(tables, panel, model, step, expected, groups):
    tables["B2_intersections"].append({"panel": panel, "model": model, "checkpoints": step,
                                     "intended_questions": expected, **{k: len(v) for k, v in groups.items()}})


def sets_across_checkpoints(stages):
    return {measure: set.intersection(*(row[measure] for row in stages.values()))
            for measure in next(iter(stages.values()))}


def arithmetic_coverage(tables):
    cal = ARTIFACTS / "20261127-informative-cuts/calibration"
    tasks = load(cal / "frozen_input.json")["tasks"]
    rows = read_database(cal)
    attr = read_database(VALIDATION / "attribution/main")
    reference = load(ROOT / "refine-logs/COMMON_COHORT_RANKS_20261128.json")
    archived = load(VALIDATION / "attribution/main/analysis.json")
    studies = {}
    for step in cuts.PINS:
        folds = {"ea": ([set(), set()], [set(), set()]), "am": ([set(), set()], [set(), set()]),
                 "attribution": ([set()], [set()])}
        status = Counter()
        for task in tasks:
            item = task["id"]
            lookup = lambda arm, draw: rows[cuts.key(task, step, arm, draw)]["answer"]
            for index, draws in enumerate(cuts.GROUPS):
                for name, control, arms in (("ea", "reference", cuts.CUTS), ("am", "clean", cuts.ERRORS)):
                    values = [lookup(arm, draw) for arm in arms for draw in draws]
                    if lookup(control, 0) is not None:
                        if any(v is not None for v in values):
                            folds[name][0][index].add(item)
                        if None not in values:
                            folds[name][1][index].add(item)
            result = attr[f"{step}|{item}"]["status"]
            status[result] += 1
            if result != "target_missing":
                folds["attribution"][0][0].add(item)
            if result == "ok":
                folds["attribution"][1][0].add(item)
        joint = set.intersection(*folds["ea"][1], *folds["am"][1], *folds["attribution"][1])
        compare(len(joint), archived["per_stage"][step]["n_all_mechanisms"], f"Arithmetic B2 {step}")
        studies[step] = coverage_fields(tables, "single_path_calibration", "olmo", step, len(tasks), folds, joint,
                                       target_status=status)
        direct = {t["id"] for t in tasks if all(cuts.one_score(t, step, rows, draws) is not None for draws in cuts.GROUPS)}
        check(direct == studies[step]["ea_and_am"], f"Arithmetic EA/AM completion mismatch at {step}")
    all_stages = sets_across_checkpoints(studies)
    intersection_row(tables, "single_path_calibration", "olmo", "all_three_checkpoints", len(tasks), all_stages)
    check(all_stages["all_three"] == set(reference["task_ids"]), "Arithmetic 53-case cross-stage set changed")
    return all_stages


def proof_coverage(tables, tasks, digest, generations):
    selected = subset_for_ea(tasks)
    expected = load(PROOF / "proofwriter_attribution_analysis.json")
    attribution = pw.read_attribution(PROOF / "supplements/attribution", PROOF / "raw", digest, selected)
    check(set(attribution) == set(pw.MODELS_WITH_CHECKPOINTS), "ProofWriter attribution files incomplete")
    stages = defaultdict(dict)
    for model, rows in attribution.items():
        outputs = generations[model]
        folds = {name: ([set(), set()], [set(), set()]) for name in ("ea", "am", "attribution")}
        status = Counter(row["status"] for row in rows.values())
        for task in selected:
            item = task["id"]
            for i, group in enumerate(pw.FOLDS):
                for measure, usable in (("ea", pw.ea_fold(task, outputs, group) is not None),
                                        ("am", pw.per_task_fold(task, outputs, group, 1) is not None)):
                    if usable:
                        folds[measure][0][i].add(item)
                        folds[measure][1][i].add(item)
                if rows[item, i]["status"] != "target_missing":
                    folds["attribution"][0][i].add(item)
                if rows[item, i]["status"] == "ok":
                    folds["attribution"][1][i].add(item)
        family, step = model.split("/")
        joint = set.intersection(*(group for _, complete in folds.values() for group in complete))
        compare(len(joint), expected["per_checkpoint"][model]["n_common"], f"ProofWriter B2 {model}")
        stages[family][step] = coverage_fields(tables, LOGIC, family, step, len(selected), folds, joint,
                                              target_status=status)
    for family, study in stages.items():
        across = sets_across_checkpoints(study)
        compare(len(across["all_three"]), expected["within_trajectory"][family]["n_joint_all_stages_and_folds"],
                f"{family} shared three-measure B2")
        intersection_row(tables, LOGIC, family, "all_three_checkpoints", len(selected), across)
    return attribution, expected


def latex_rows(path, label):
    source = path.read_text(encoding="utf-8")
    scoped = source.split(r"\label{" + label + "}", 1)[1].split(r"\end{table}", 1)[0]
    scoped = re.sub(r"\\ensuremath\{(-)\}", r"\1", scoped)
    return [[column.strip() for column in line.removesuffix(r"\\").split(" & ")]
            for row in scoped.splitlines() if "&" in (line := row.strip()) and not line.startswith(("\\", "&"))]


def as_interval(text):
    return [float(v.strip()) for v in text.strip("[]").split(",")]


def rounded(values, precision):
    return [float(f"{v:.{places}f}") for v, places in zip(values, precision, strict=True)]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_exports(arithmetic, logic, correlations):
    result_file = V3 / "sections/05-results.tex"
    appendix_file = V3 / "sections/appendices.tex"
    previous = ROOT / "KBS_诊断材料_20261128"
    primary = [arithmetic[key] for key in (("olmo", 200), ("olmo", 1400), ("olmo", 2600), ("qwen", 1700))]
    primary += [logic["qwen/step-1700", "mirrored", "continue"]]
    fields = ("critical_hit_pct", "noncritical_hit_pct", "difference_pp", "ci95_pp_lower", "ci95_pp_upper",
              "missing_bounds_pp_lower", "missing_bounds_pp_upper")
    for i, (cols, actual, old) in enumerate(zip(latex_rows(result_file, "tab:main"), primary,
                                               read_csv(previous / "CAPE-CoT_Paired_Edit_Results.csv"), strict=True), 1):
        check(cols[1] == f'{actual["scorable_pairs"]}/{actual["intended_pairs"]}', f"Table 3 row {i} sample")
        observed = [float(f) for f in cols[2:5]] + as_interval(cols[5]) + as_interval(cols[6])
        point = [actual[key] for key in fields]
        check(observed == rounded(point, [1, 1, 2, 2, 2, 2, 2]), f"Table 3 row {i} values differ")
        for key in ("intended_pairs", "scorable_pairs", "critical_hits", "noncritical_hits"):
            check(int(old[key]) == actual[key], f"Table 3 previous CSV row {i} {key}")
        for col, value in zip(("critical_hit_pct", "noncritical_hit_pct", "critical_minus_noncritical_pp",
                               "ci95_lower_pp", "ci95_upper_pp"), point[:5], strict=True):
            check(math.isclose(float(old[col]), value, abs_tol=1e-12, rel_tol=0), f"Previous pair CSV row {i} {col}")
    combinations = [(model, variant, "continue") for model in pw.MODELS for variant in ("native", "mirrored")]
    for i, (cols, key) in enumerate(zip(latex_rows(appendix_file, "tab:proofwriter"), combinations, strict=True), 1):
        result = logic[key]
        check(cols[2] == f'{result["scorable_pairs"]}/{result["intended_pairs"]}', f"Appendix A.1 row {i} sample")
        displayed = [float(cols[3])] + as_interval(cols[4]) + as_interval(cols[5])
        check(displayed == rounded([result[f] for f in fields[2:]], [2] * 5), f"Appendix A.1 row {i} values")
    rank_rows = (("900", "measure_repeatability", "old_am", None),
                 ("900", "measure_repeatability", "attribution", None),
                 ("900", "fold_correlations", "old_am|attribution", 0),
                 ("900", "fold_correlations", "old_am|attribution", 1),
                 ("1700", "fold_correlations", "old_am|attribution", 0),
                 ("1700", "fold_correlations", "old_am|attribution", 1),
                 ("1700", "fold_correlations", "raw_endpoint|attribution", 0),
                 ("1700", "fold_correlations", "raw_endpoint|attribution", 1))
    for i, (cols, old, (step, section, measure, fold)) in enumerate(zip(
            latex_rows(result_file, "tab:ranks"), read_csv(previous / "CAPE-CoT_Table_2.csv"), rank_rows, strict=True), 1):
        record = correlations["per_checkpoint"][f"qwen/step-{step}"][section][measure]
        if fold is not None:
            record = record[fold]
        check(cols[:2] == [step, str(record["n_tasks"])], f"Table 4 row {i} sample")
        point, bounds = cols[-1].split(" ", 1)
        expected = [record["tau_b"], *record["interval_95"]]
        check([float(point), *as_interval(bounds)] == rounded(expected, [3] * 3), f"Table 4 row {i} values")
        check([old["checkpoint_step"], old["common_questions"]] == cols[:2], f"Rank CSV row {i} sample")
        for column, value in zip(("kendall_tau_b", "ci95_lower", "ci95_upper"), expected, strict=True):
            check(math.isclose(float(old[column]), value, abs_tol=1e-12, rel_tol=0), f"Rank CSV row {i} {column}")
    return {"Table 3": len(primary), "Table 4": len(rank_rows), "Table A.1": len(combinations),
            "previous_paired_edit_csv": len(primary), "previous_rank_csv": len(rank_rows)}


def human_sample(tables, numeric_tasks, logic_tasks):
    rng = random.Random(261128)
    samples = []
    for task in rng.sample(numeric_tasks, 25):
        query = rng.randrange(2)
        critical, noncritical = ("first", "second")[query], ("second", "first")[query]
        common = (task, "step_200", query, "late")
        clean, edited, control = (numeric.make_job(*common, arm, False) for arm in ("clean", critical, noncritical))
        samples.append((MATCHED, task["id"], query, clean["task"]["prompt"], clean["prefix"],
                        edited["prefix"], control["prefix"]))
    for variant, n in (("native", 12), ("mirrored", 13)):
        for task in rng.sample([task for task in logic_tasks if task["variant"] == variant], n):
            prefixes = task["prefixes"][0]
            samples.append((variant, task["id"], None, task["prompt"], prefixes["original"], prefixes["critical"],
                            prefixes["noncritical"]))
    rng.shuffle(samples)
    for i, (panel, item, query, prompt, clean, critical, noncritical) in enumerate(samples, 1):
        first_is_critical = rng.randrange(2) == 0
        a, b = (critical, noncritical) if first_is_critical else (noncritical, critical)
        tables["B1_human_review_blank"].append({"review_id": i, "panel": panel, "question": prompt,
            "original_prefix": clean, "edit_A": a, "edit_B": b, "reviewer_id": None, "reviewer_critical_arm": None,
            "reviewer_control_retains_original_answer": None, "reviewer_matches_edit_type": None, "notes": None})
        tables["B1_human_review_key"].append({"review_id": i, "item": item, "query": query,
                                              "solver_critical_arm": "A" if first_is_critical else "B"})


def write_tables(directory, tables, checks):
    directory.mkdir(exist_ok=True, parents=True)
    for table, records in tables.items():
        columns = list(dict.fromkeys(field for row in records for field in row))
        with (directory / f"{table}.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(records)
    (directory / "verification.json").write_text(json.dumps(checks, indent=2, ensure_ascii=False) + "\n",
                                                 encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tables = defaultdict(list)
    arithmetic, numeric_tasks = main_numeric(tables)
    arithmetic_holdout(tables)
    source_recipient_controls(tables)
    print("Rebuilt arithmetic matches and replay controls.", flush=True)
    logic_tasks, digest, generations, logic = logic_summary(tables)
    print("Rebuilt ProofWriter matches and repeatability.", flush=True)
    arithmetic_coverage(tables)
    attribution, archived = proof_coverage(tables, logic_tasks, digest, generations)
    correlations = pw.attribution_panel(subset_for_ea(logic_tasks), generations, attribution)
    compare(correlations, archived, "ProofWriter joint attribution analysis")
    checked = verify_exports(arithmetic, logic, correlations)
    human_sample(tables, numeric_tasks, logic_tasks)
    checks = {"manuscript_sha256": sha256(V3 / "main.tex"), "proofwriter_cases_sha256": digest,
              "matched_displayed_rows": checked,
              "csv_rows": {name: len(rows) for name, rows in tables.items()},
              "qwen_1700_paired_endpoint_attribution": correlations["per_checkpoint"]["qwen/step-1700"]
                  ["fold_correlations"]["paired_endpoint|attribution"]}
    write_tables(args.out, tables, checks)
    print(json.dumps(checks, indent=2), flush=True)


if __name__ == "__main__":
    main()
