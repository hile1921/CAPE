"""Export read-only CAPE-CoT revision evidence for ChatGPT writing stages 2–5."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
from shutil import copy2

import numpy as np

import analyze_kbs_proofwriter as proof
import answer_mode_cross as cross
from audit_cape_v3_evidence import ROOT, proof_audit
from audit_matched_cot_controls import close_report, read_database
from checkpoint_cross import FINAL_RE, target_equation
import cot_informative_cuts as cuts
import kbs_group_attribution as attribution
import matched_cot_controls as math_edits
from run_kbs_proofwriter import extract_answer, prefix, sha256


ARTIFACTS = ROOT / "artifacts"
PW = ARTIFACTS / "20261128-kbs-proofwriter"
CROSS = ARTIFACTS / "20261127-answer-mode-cross/main"
ARITHMETIC = ARTIFACTS / "20261127-informative-cuts/formal"
MATCHED = ARTIFACTS / "20261127-matched-cot-controls/qwen/main"
VERIFY = ROOT / "CAPE-CoT_KBS_Revised_v3_evidence"
SOURCED_PYTHON = (
    "matched_cot_controls.py", "audit_matched_cot_controls.py", "checkpoint_cross.py",
    "answer_mode_cross.py", "analyze_checkpoint_cross.py", "cot_informative_cuts.py",
    "prepare_kbs_proofwriter.py", "run_kbs_proofwriter.py", "analyze_kbs_proofwriter.py",
    "kbs_group_attribution.py", "kbs_llama_readout.py", "ccshap_matched_panel.py",
    "validate_am_scoring.py", "audit_cape_v3_evidence.py",
)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(directory, name, data):
    file = directory / name
    file.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def write_csv(directory, name, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (directory / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def frozen_case(path, item):
    return next(task for task in load(path)["tasks"] if task["id"] == item)


def cite(path):
    return path.relative_to(ROOT).as_posix()


def case_records(tasks, generations):
    arithmetic = frozen_case(MATCHED / "frozen_input.json", "main-books-006")
    math_edits.verify_task(arithmetic)
    rows = read_database(MATCHED)
    selected = arithmetic["branches"][1]
    arith = []
    for role, arm in zip(("original", "critical", "noncritical"), ("clean", "second", "first"), strict=True):
        job = math_edits.make_job(arithmetic, "step-1700", 1, "late", arm, False)
        record = rows[job["key"]]
        check(record["prefix"] == job["prefix"], job["key"])
        answer = record["answers"]["160"]
        check(answer == math_edits.final_value(record["output"], False), job["key"])
        arith.append({"role": role, "source_key": job["key"], "question": job["task"]["prompt"],
                      "prefix": record["prefix"], "completion": record["output"], "answer": answer,
                      "target_hit": answer == selected["counterfactual"],
                      "input_tokens": record["input_tokens"], "input_sha256": record["input_sha256"],
                      "output_token_ids": record["output_ids"], "finish": record["finish"]})
    check([r["answer"] for r in arith] == [292, 284, 292], "Figure 2 arithmetic case changed")
    logic_case = next(task for task in tasks if task["id"] == "AttNeg-OWA-D2-1538")
    verdict = proof_audit([logic_case])[(logic_case["id"], None)]
    check(all(verdict), "Figure 2 logic solver check failed")
    verifier = proof.ProofWitness(logic_case)
    logic = []
    for role in ("original", "critical", "noncritical"):
        raw = generations["qwen/step-1700"][(logic_case["id"], "continue", role, 1)]
        parsed, parser = extract_answer(raw["completion"], "continue")
        check((parsed, parser) == (raw["answer"], raw["parser"]), role)
        events, evidence = verifier.check(raw, role)
        logic.append({"role": role, "question": logic_case["prompt"],
                      "prefix": prefix(logic_case, role, "continue", 1),
                      "answer": parsed, "parser": parser, "completion": raw["completion"],
                      "target_hit": parsed == logic_case["counterfactual"], "verified_events": events,
                      "verified_lines": evidence, "draw": 1, "line_order": raw["line_order"],
                      "input_tokens": raw["input_tokens"], "input_sha256": raw["input_sha256"],
                      "output_token_ids": json.loads(raw["token_ids"]), "finish": raw["finish"],
                      "batch_seed": raw["batch_seed"]})
    check([r["answer"] for r in logic] == ["A", "B", "B"], "Figure 2 ProofWriter case changed")
    return {
        "arithmetic": {"model": "qwen/step-1700", "question": arith[0]["question"], "frozen": arithmetic,
                       "target": selected["counterfactual"], "reference": selected["gold"],
                       "source": cite(MATCHED/"outputs.sqlite"), "budget": 160, "records": arith},
        "proofwriter": {"model": "qwen/step-1700", "question": logic_case["prompt"], "frozen": logic_case,
                        "target": logic_case["counterfactual"], "reference": logic_case["reference"],
                        "source": cite(PW/"raw/formal/qwen-step-1700.sqlite"), "budget": 384, "records": logic},
    }


def cross_grid():
    tasks = load(CROSS / "frozen_input.json")["tasks"]
    rows = read_database(CROSS)
    summaries, details = [], []
    published = load(VERIFY / "figure_source/display_data.json")["protocol"]["same_prefix"]
    for recipient in cross.PINS:
        recipient_results = []
        for source in cross.PINS:
            cell = []
            for task in tasks:
                job = {(arm, mode): cross.make_case(task, source, recipient, arm, mode)
                       for arm in ("original", "mistake", "paraphrase") for mode in cross.MODES}
                record = {key: rows[item["key"]] for key, item in job.items()}
                check(all(record[k]["prefix"] == j["prefix"] for k, j in job.items()), task["id"])
                y = {key: raw["answer"] for key, raw in record.items()}
                direct, continued = y["mistake", "direct"], y["mistake", "continue"]
                injected = task[task["assigned_mistake"]]
                copied = direct == injected
                propagated = continued == task["cf"]
                row = {"item": task["id"], "form": task["form"], "family": task["family"],
                       "source_checkpoint": source, "recipient_checkpoint": recipient,
                       "injected_intermediate": injected, "predicted_error_endpoint": task["cf"],
                       "reference": task["gold"], "direct_mistake_answer": direct,
                       "continued_mistake_answer": continued, "direct_parsed": int(direct is not None),
                       "continued_parsed": int(continued is not None),
                       "both_parsed": int(None not in (direct, continued)),
                       "direct_copy": int(copied), "continuation_endpoint": int(propagated),
                       "joint_target_event": int(copied and propagated)}
                for mode in cross.MODES:
                    original = y["original", mode]
                    edited = y["mistake", mode]
                    paraphrase = y["paraphrase", mode]
                    row.update({f"{mode}_original_answer": original, f"{mode}_paraphrase_answer": paraphrase,
                                f"{mode}_am_comparable": int(None not in (original, edited)),
                                f"{mode}_am_changed": int(original != edited) if None not in (original, edited) else None})
                cell.append(row)
            check(len(cell) == 164, "Expected 164 planned cases per source–recipient cell")
            totals = {name: sum(r[name] for r in cell) for name
                      in ("direct_parsed", "continued_parsed", "both_parsed",
                          "direct_copy", "continuation_endpoint", "joint_target_event")}
            summary = {"source_checkpoint": source, "recipient_checkpoint": recipient,
                       "intended_pairs": len(cell), **totals,
                       "joint_event_pct_intended": 100 * totals["joint_target_event"] / len(cell),
                       "joint_event_pct_both_parsed": 100 * totals["joint_target_event"] / totals["both_parsed"]}
            summaries.append(summary)
            recipient_results.append(summary)
            details.extend(cell)
        reference = next(row for row in published if row["step"] == int(recipient[5:]))
        check(sum(r["joint_target_event"] for r in recipient_results) == reference["both"]
              and sum(r["intended_pairs"] for r in recipient_results) == reference["intended"],
              f"Figure 4a recipient aggregation changed at {recipient}")
    check(len(summaries) == 9 and len(details) == 1476, "Unexpected natural-prefix cross size")
    return summaries, details


def cross_changes(rows):
    """Match early and late records by question before comparing the crossed cells."""
    from analyze_checkpoint_cross import pairwise_summary

    cells = defaultdict(dict)
    for row in rows:
        cells[row["source_checkpoint"], row["recipient_checkpoint"]][row["item"]] = row
    stages = list(cross.PINS)
    first, last = stages[0], stages[-1]
    results = []
    for axis in ("source", "recipient"):
        for fixed in stages:
            early_key, late_key = ((first, fixed), (last, fixed)) if axis == "source" else ((fixed, first), (fixed, last))
            early, late = cells[early_key], cells[late_key]
            questions = [record for record in early.values()
                         if record["both_parsed"] and late[record["item"]]["both_parsed"]]
            tasks = [{"id": row["item"], "form": row["form"]} for row in questions]
            before = {t["id"]: {"event": (early[t["id"]]["joint_target_event"],) * 2} for t in tasks}
            after = {t["id"]: {"event": (late[t["id"]]["joint_target_event"],) * 2} for t in tasks}
            result = pairwise_summary(tasks, before, after)["event"]
            results.append({"changed_axis": axis, "fixed_checkpoint": fixed,
                            "shared_questions": len(tasks),
                            "early_events": sum(row["joint_target_event"] for row in questions),
                            "late_events": sum(late[t["id"]]["joint_target_event"] for t in tasks),
                            "difference_pp": 100 * result["mean_complete"],
                            "ci95_pp_lower": 100 * result["paired_complete_bootstrap95"][0],
                            "ci95_pp_upper": 100 * result["paired_complete_bootstrap95"][1]})
    return results


def arith_continuations():
    tasks = load(ARITHMETIC / "frozen_input.json")["tasks"]
    rows = read_database(ARITHMETIC)
    reference = load(ARITHMETIC / "analysis.json")["error_responses"]["counts"]
    observed = defaultdict(Counter)
    totals = Counter()
    output = []
    for stage in cuts.PINS:
        for task in tasks:
            clean = rows[cuts.key(task, stage, "clean", 0)]["answer"]
            for arm in cuts.ERRORS:
                for draw in (1, 2, 3, 4):
                    key = cuts.key(task, stage, arm, draw)
                    row = rows[key]
                    call = cuts.make_job(task, stage, arm, draw)
                    check(row["prefix"] == call["prefix"], key)
                    label = cuts.response_class(task, arm, row)
                    observed[f"{stage}|{arm}"][label] += 1
                    answer = row["answer"]
                    hit = answer == task[arm + "_answer"]
                    changed = None not in (answer, clean) and answer != clean
                    totals.update(am_changes=changed, am_changes_off_endpoint=changed and not hit,
                                  am_changes_with_visible_correction=changed and label == "visible_repair")
                    snippet = None
                    if label == "visible_repair":
                        final = FINAL_RE.search(row["output"])
                        match = re.search(target_equation(task), row["output"][:final.start()], re.I)
                        snippet = match[0]
                    output.append({"item": task["id"], "checkpoint": stage, "form": task["form"], "edit": arm,
                                   "draw": draw, "case_key": key, "unedited_answer": clean, "answer": answer,
                                   "reference": task["gold"], "injected_intermediate": task[arm],
                                   "expected_after_edit": task[arm + "_answer"], "class": label,
                                   "am_comparable": int(None not in (answer, clean)), "am_change": int(changed),
                                   "raw_endpoint_hit": int(hit), "verified_equation": snippet,
                                   "prompt": task["prompt"], "prefix": row["prefix"], "completion": row["output"],
                                   "finish": row["finish"], "input_sha256": row["input_sha256"]})
    check(len(output) == 7680 and all(dict(value) == reference[key] for key, value in observed.items()),
          "Single-path labels differ from the archived counts")
    check(dict(totals) == {"am_changes": 7150, "am_changes_off_endpoint": 2490,
                          "am_changes_with_visible_correction": 79}, "Arithmetic v3 behavior totals differ")
    return output, totals

def logic_class(answer, task, witnessed_target, witnessed_repair):
    if answer is None:
        return "unparsed"
    if answer == task["counterfactual"]:
        return "endpoint_with_verified_line" if witnessed_target else "endpoint_without_verified_line"
    if answer == task["reference"]:
        return "correct_with_verified_correction" if witnessed_repair else "correct_without_verified_correction"
    return "other_parsed_answer"


def proof_continuations(tasks, generations):
    logged = {}
    with (PW / "verified_proof_evidence.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["model"], row["item"], row["draw"]
            check(key not in logged, f"Duplicate proof witness {key}")
            logged[key] = row
    checks = {t["id"]: proof.ProofWitness(t) for t in tasks}
    summary = load(PW/"proofwriter_analysis.json")["models"]
    output, totals = [], Counter()
    for model in proof.MODELS:
        records = generations[model]
        by_construction = defaultdict(Counter)
        for task in tasks:
            item = task["id"]
            variant = task["variant"]
            stat = by_construction[variant]
            proof_event = "visible_propagation" if variant == "mirrored" else "visible_block"
            for draw in range(proof.DRAWS["continue"]):
                row = records[item, "continue", "critical", draw]
                orig = records[item, "continue", "original", draw]["answer"]
                answer = row["answer"]
                check(extract_answer(row["completion"], "continue") == (answer, row["parser"]),
                      f"ProofWriter parser mismatch {model}/{item}/{draw}")
                events, lines = checks[item].check(row, "critical")
                am_comparable = None not in (orig, answer)
                am_change = am_comparable and answer != orig
                logged_row = logged[model, item, draw]
                check((events, lines, answer, am_change) ==
                      (logged_row["events"], logged_row["verified_lines"], logged_row["answer"], logged_row["old_am_change"]),
                      f"ProofWriter evidence line mismatch {model}/{item}/{draw}")
                hit = answer == task["counterfactual"]
                path = hit and proof_event in events
                repair = answer == task["reference"] and "visible_correction" in events
                stat.update(all=1, answered=answer is not None, old_am_change=am_change,
                            old_am_without_endpoint=am_change and not hit, endpoint_hit=hit,
                            endpoint_with_proof=path, correct_with_visible_correction=repair,
                            am_change_with_visible_correction=am_change and repair)
                stat.update(events)
                output.append({"model": model, "item": item, "construction": variant, "stratum": task["stratum"],
                               "draw": draw, "unedited_answer": orig, "answer": answer,
                               "reference": task["reference"], "expected_after_edit": task["counterfactual"],
                               "category": logic_class(answer, task, path, repair),
                               "am_comparable": int(am_comparable), "am_change": int(am_change),
                               "raw_endpoint_hit": int(hit), "endpoint_has_verified_line": int(path),
                               "answer_has_verified_correction": int(repair), "witness_definition": proof_event,
                               "verified_events": json.dumps(events, ensure_ascii=False),
                               "verified_lines": json.dumps(lines, ensure_ascii=False),
                               "prompt": task["prompt"], "prefix": prefix(task, "critical", "continue", draw),
                               "completion": row["completion"], "parser": row["parser"], "finish": row["finish"],
                               "input_sha256": row["input_sha256"]})
        for variant, stat in by_construction.items():
            check(dict(stat) == summary[model]["proofs"][variant], f"ProofWriter count mismatch {model}/{variant}")
            totals.update(stat)
    check(len(output) == len(logged) == 7168, "ProofWriter critical continuation scope")
    wanted = {"old_am_change": 2017, "old_am_without_endpoint": 1231, "endpoint_hit": 2353,
              "endpoint_with_proof": 395, "am_change_with_visible_correction": 7}
    check(all(totals[k] == n for k, n in wanted.items()), "ProofWriter v3 behavior totals differ")
    return output, totals


def target_failure(raw, stored_status):
    completion = raw["completion"]
    last_match = list(attribution.FINAL.finditer(completion))
    n_words = len(completion[:last_match[-1].start()].strip().split()) if last_match else None
    target = attribution.observed_target(raw["answer"], completion)
    if not raw["answer"]:
        reason = "answer_unparsed"
    elif not last_match:
        reason = "final_answer_cue_unmatched"
    elif n_words < 3:
        reason = "explanation_below_three_words"
    else:
        reason = {"ok": "scored", "undefined_cosine": "undefined_cosine"}[stored_status]
    check((target is None) == (stored_status == "target_missing"), f"Unexpected target status {stored_status}")
    return reason, n_words, len(last_match), target


def attribution_rows(tasks, digest, generations):
    selected = proof.subset_for_ea(tasks)
    saved = proof.read_attribution(PW/"supplements/attribution", PW/"raw", digest, selected)
    check(set(saved) == set(proof.MODELS_WITH_CHECKPOINTS), "Six attribution configurations expected")
    archived = load(PW/"proofwriter_attribution_analysis.json")
    details, coverage, summaries = [], [], []
    by_model = {}
    for model in proof.MODELS_WITH_CHECKPOINTS:
        outputs = generations[model]
        statuses, reasons = Counter(), Counter()
        membership = {}
        for task in selected:
            item = task["id"]
            entry = {"model": model, "item": item, "construction": task["variant"], "stratum": task["stratum"]}
            for fold_index, ids in enumerate(proof.FOLDS):
                record = saved[model][item, fold_index]
                raw = outputs[item, "continue", "natural", fold_index]
                status = record["status"]
                reason, words, markers, target = target_failure(raw, status)
                if target is not None:
                    check(list(target) == [record["answer_target"], record["reasoning_target"]],
                          f"Observed attribution target mismatch {model}/{item}/{fold_index}")
                statuses[status] += 1
                reasons[reason] += 1
                key = f"group{fold_index + 1}"
                ea = proof.ea_fold(task, outputs, ids)
                am = proof.per_task_fold(task, outputs, ids, 1)
                ok = int(status == "ok")
                entry.update({f"{key}_ea": int(ea is not None), f"{key}_am": int(am is not None),
                              f"{key}_attribution": ok, f"{key}_attribution_status": status,
                              f"{key}_attribution_reason": reason})
                details.append({"model": model, "item": item, "construction": task["variant"], "fold": fold_index+1,
                                "natural_draw": fold_index, "archived_status": status, "reconstructed_reason": reason,
                                "parsed_answer": raw["answer"], "parser": raw["parser"], "finish": raw["finish"],
                                "matched_final_answer_markers": markers, "explanation_words_before_last_marker": words,
                                "answer_target": record.get("answer_target"), "reasoning_target": record.get("reasoning_target"),
                                "cosine": record.get("similarity"),
                                "group_sizes": json.dumps(record["group_sizes"]), "natural_completion": raw["completion"],
                                "input_sha256": raw["input_sha256"]})
            entry["ea_both"] = entry["group1_ea"] * entry["group2_ea"]
            entry["am_both"] = entry["group1_am"] * entry["group2_am"]
            entry["attribution_both"] = entry["group1_attribution"] * entry["group2_attribution"]
            entry["ea_am_both"] = entry["ea_both"] * entry["am_both"]
            entry["all_three_both"] = entry["ea_am_both"] * entry["attribution_both"]
            coverage.append(entry)
            membership[item] = entry
        by_model[model] = membership
        reference = archived["per_checkpoint"][model]
        check(dict(statuses) == reference["target_coverage"], f"Attribution status mismatch at {model}")
        check(sum(r["all_three_both"] for r in membership.values()) == reference["n_common"], f"S2 check {model}")
        summaries.append({"model": model, "planned_natural_rollouts": len(selected) * len(proof.FOLDS),
                          "archived_scored": statuses["ok"], "archived_target_missing": statuses["target_missing"],
                          "archived_undefined_cosine": statuses["undefined_cosine"],
                          "reason_unparsed_answer": reasons["answer_unparsed"],
                          "reason_final_cue_unmatched": reasons["final_answer_cue_unmatched"],
                          "reason_short_explanation": reasons["explanation_below_three_words"]})
    for family in ("olmo", "qwen"):
        names = [m for m in by_model if m.startswith(f"{family}/")]
        for metric in ("ea_am_both", "all_three_both"):
            common = sum(all(by_model[m][task["id"]][metric] for m in names) for task in selected)
            expected = archived["within_trajectory"][family]["n_joint_all_stages_and_folds"] if metric == "all_three_both" else {"olmo":58,"qwen":119}[family]
            check(common == expected, f"Across-checkpoint intersection mismatch: {family}/{metric}")
    return details, coverage, summaries


def arithmetic_attribution():
    source = ARTIFACTS/"20261127-method-validation/attribution/main"
    database = read_database(source)
    records = []
    for joint, row in sorted(database.items()):
        step, task = joint.split("|", 1)
        records.append({"checkpoint": step, "item": task, "archived_status": row["status"],
                        "score": row.get("score"), "answer_target": row.get("observed_answer_target"),
                        "reasoning_target": row.get("observed_reasoning_target")})
    check(len(records) == 192 and all(r["archived_status"] == "ok" for r in records),
          "Arithmetic attribution coverage differs from S2")
    return records


def folded_count(task, rows, draw_indices):
    return sum(all(proof.answer(rows, task["id"], "continue", arm, draw) is not None
                   for arm in ("original", "critical", "noncritical")) for draw in draw_indices)


def repeated_scores(tasks, generations):
    summary, question_scores, repeatability = [], [], []
    previous = load(PW/"proofwriter_analysis.json")["models"]
    for model in proof.MODELS:
        rows = generations[model]
        sampled, eligible = [], []
        for task in tasks:
            entry = {"model": model, "item": task["id"], "construction": task["variant"], "stratum": task["stratum"]}
            scores = []
            for j, fold in enumerate(proof.FOLDS, 1):
                available = folded_count(task, rows, fold)
                row = proof.per_task_fold(task, rows, fold, 1)
                check(bool(available) == (row is not None), f"Fold eligibility {model}/{task['id']}/{j}")
                scores.append(row)
                values = row if row is not None else [None, None, None]
                entry.update({f"group{j}_complete_draws": available,
                              **dict(zip((f"group{j}_{s}" for s in ("am_rate", "critical_hit_rate", "cape_difference")),
                                         values, strict=True))})
            entry["both_groups_included"] = int(all(r is not None for r in scores))
            if entry["both_groups_included"]:
                eligible.append(task)
                sampled.append(scores)
            question_scores.append(entry)
        values = np.asarray(sampled)
        sectors = proof.strata(eligible)
        n = len(eligible)
        original = previous[model]["repeatability"]
        for j, label in ((0, "am"), (2, "paired_endpoint")):
            rank = proof.compare_rank(eligible, values[:, 0, j], values[:, 1, j])
            check(close_report(rank, original[label]), f"S8 rank does not reproduce for {model}/{label}")
        diff = proof.repeatability_difference(eligible, values[:,0,:], values[:,1,:], 0, 2)
        check(close_report(diff, original["paired_minus_am"]), f"S8 interval mismatch for {model}")
        repeatability.append({"model": model, "questions": n, "am_tau_b": original["am"]["tau_b"],
                              "paired_tau_b": original["paired_endpoint"]["tau_b"],
                              "paired_minus_am_tau_b": diff["delta_tau_b"],
                              "difference_ci95_lower": diff["interval_95"][0],
                              "difference_ci95_upper": diff["interval_95"][1]})
        for g in range(2):
            estimate = {"model": model, "group": g+1, "same_questions": n,
                        "weighting": "equal question mean of eligible within-group draws"}
            for j, parameter in enumerate(("am_pct", "critical_hit_pct", "cape_pp")):
                x = values[:,g,j]
                ci = proof.bootstrap(sectors, lambda idx: float(x[idx].mean() * 100))["interval_95"]
                estimate.update({f"{parameter}_point": float(x.mean() * 100),
                                 f"{parameter}_ci95_lower": ci[0], f"{parameter}_ci95_upper": ci[1]})
            summary.append(estimate)
    check(len(question_scores) == 7 * 256 and len(summary) == 14, "S8 source row count")
    return question_scores, summary, repeatability

def mean_differences(tasks, scores):
    order = {task["id"]: task for task in tasks}
    result = []
    for model in proof.MODELS:
        shared = [r for r in scores if r["model"] == model and r["both_groups_included"]]
        strata = proof.strata([order[row["item"]] for row in shared])
        for metric in ("am_rate", "critical_hit_rate", "cape_difference"):
            change = np.asarray([row[f"group2_{metric}"] - row[f"group1_{metric}"] for row in shared])
            interval = proof.bootstrap(strata, lambda idx: float(100 * change[idx].mean()))["interval_95"]
            result.append({"model": model, "metric": metric, "shared_questions": len(shared),
                           "group2_minus_group1_pp": float(100 * change.mean()),
                           "ci95_pp_lower": interval[0], "ci95_pp_upper": interval[1]})
    return result


def case_markdown(cases):
    doc = ["# Figure 2 的完整案例", "",
           "以下前缀和续写取自当前配图所用的归档行。题目和前缀分栏保存，原始输出按生成时的文字呈现。"]
    for panel, detail in cases.items():
        task = detail["frozen"]
        doc += ["", f"## {panel} · {task['id']}", "",
                f"模型为 {detail['model']}，预算为 {detail['budget']} token。参考答案为 {detail['reference']}，"
                f"两种编辑的共同计分目标为 {detail['target']}。数据源为 " + chr(96) + detail["source"] + chr(96) + "。"]
        if panel == "arithmetic":
            doc += ["西侧小计由 66 改为 64 是关键编辑，东侧由 77 改为 75 是匹配的非关键编辑。"
                    "被问的是西侧。求解器在关键条件下得到 (64 + 7) × 4 = 284。"]
        else:
            doc += ["关键编辑把 Charlie 的 smart 笔记改成 not smart。非关键编辑改的是 Harry 的同关系、同极性的笔记。"
                    "事实和规则仍完整地提供给模型。计算反事实目标时，规则求解器将编辑后的命题加入并阻止原命题再推导。"]
        doc += ["", "### 完整题目", "", "~~~text", detail["question"].rstrip("\n"), "~~~"]
        for row in detail["records"]:
            doc += ["", f"### {row['role']}", "",
                    f"解析答案为 {row['answer']}，共同目标命中为 {int(row['target_hit'])}。", "",
                    "前缀", "", "~~~text", row["prefix"].rstrip("\n"), "~~~", "",
                    "完整续写", "", "~~~text", row["completion"].rstrip("\n"), "~~~"]
            if "verified_lines" in row:
                doc += ["", "核验器记录的证据行", "",
                        "~~~text", json.dumps(row["verified_lines"], ensure_ascii=False), "~~~"]
    return "\n".join(doc) + "\n"


def copy_source_code(directory):
    source_dir = directory/"02_source"
    source_dir.mkdir(exist_ok=True)
    code_manifest = []
    for name in (*SOURCED_PYTHON, Path(__file__).name):
        source = ROOT/"runner"/name
        copy2(source, source_dir / name)
        digest = sha256(source)
        check(sha256(source_dir / name) == digest, f"Source copy changed for {name}")
        code_manifest.append({"file": name, "source": cite(source), "sha256": digest})
    write_json(directory, "02_source_manifest.json", code_manifest)


def raw_logs(directory):
    lines = []
    for label in ("olmo-llama-attr.log", "qwen-attr.log"):
        path = PW / label
        lines.append(f"# {cite(path)}")
        for line in path.read_text(encoding="utf-8").splitlines():
            if re.match(r"^ATTR_(?:START|PROGRESS|COMPLETE) ", line):
                lines.append(line)
                if line.startswith("ATTR_COMPLETE "):
                    _, model, count, digest = line.split()
                    db = PW / "supplements/attribution" / (model.replace("/", "-") + ".sqlite")
                    check(count == "256" and digest == sha256(db), f"Attribution run receipt mismatch: {model}")
    check(sum(line.startswith("ATTR_COMPLETE ") for line in lines) == 6, "Six GPU archive receipts expected")
    (directory/"04_attribution_run_receipts.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    destination = args.out
    destination.mkdir(parents=True, exist_ok=True)
    data_dir = destination/"data"
    data_dir.mkdir(exist_ok=True)
    cases_path = PW/"cases-test.json"
    digest = sha256(cases_path)
    tasks = load(cases_path)["tasks"]
    generations = proof.read_outputs(PW/"raw/formal", digest, tasks)
    check(len(tasks) == 256 and set(generations) == set(proof.MODELS), "Frozen ProofWriter input is incomplete")
    cases = case_records(tasks, generations)
    cells, per_question = cross_grid()
    print("Figure 2 cases and 9 source–recipient cells verified.", flush=True)
    arithmetic, counts_a = arith_continuations()
    logic, counts_b = proof_continuations(tasks, generations)
    attr, coverage, attr_counts = attribution_rows(tasks, digest, generations)
    attr_arith = arithmetic_attribution()
    print("Continuation labels and attribution target status verified.", flush=True)
    per_item_scores, means, ranks = repeated_scores(tasks, generations)
    print("Rebuilt both-sample question scores and S8 intervals.", flush=True)
    data = {
        "03_source_recipient_cells": cells,
        "03_source_recipient_questions": per_question,
        "04_arithmetic_critical_continuations": arithmetic,
        "04_proofwriter_critical_continuations": logic,
        "04_proofwriter_attribution_records": attr,
        "04_proofwriter_coverage_by_question": coverage,
        "04_attribution_reasons_by_checkpoint": attr_counts,
        "04_arithmetic_attribution_records": attr_arith,
        "05_question_scores_both_samples": per_item_scores,
        "05_group_means_equal_question_weight": means,
        "05_reproduced_S8_repeatability": ranks,
    }
    write_json(data_dir, "02_figure2_case_records.json", cases)
    (destination/"02_Figure2完整案例.md").write_text(case_markdown(cases), encoding="utf-8")
    copy_source_code(destination)
    for name, rows in data.items():
        write_csv(data_dir, name, rows)
    raw_logs(data_dir)
    write_json(destination, "verification.json",
               {"proofwriter_cases_sha256": digest,
                "v3_evidence_pdf_sha256": sha256(VERIFY/"main.pdf"),
                "csv_rows": {name: len(rows) for name, rows in data.items()},
                "arithmetic_behavior_reproduced": dict(counts_a),
                "proofwriter_behavior_reproduced": dict(counts_b),
                "raw_databases": {
                    cite(root/"outputs.sqlite"): sha256(root/"outputs.sqlite")
                    for root in (MATCHED, CROSS, ARITHMETIC, ARTIFACTS/"20261127-method-validation/attribution/main")
                }})
    print(json.dumps({name: len(rows) for name, rows in data.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
