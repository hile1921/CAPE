"""Estimate matched effects and repeatability from the frozen ProofWriter outputs."""

import argparse
from collections import Counter
from contextlib import closing
from itertools import product
import json
from pathlib import Path
import re
import sqlite3
import warnings

import numpy as np
from scipy.stats import kendalltau

from kbs_group_attribution import MODELS_WITH_CHECKPOINTS, PROTOCOL as ATTRIBUTION_PROTOCOL
from kbs_llama_readout import PROTOCOL as READOUT_PROTOCOL
from prepare_kbs_proofwriter import EDITS, closure, negate, sentence
from run_kbs_proofwriter import DRAWS, MODELS, PROTOCOL, schedules, sha256, subset_for_ea


FOLDS = ((0, 1), (2, 3))
BOOTSTRAPS = 2_000
RANK_BOOTSTRAPS = 1_000
LINE = re.compile(r"^\s*(?:[-*]\s+)?(?:\*\*)?(?:(Blocked|Using|Apply|From|By)\s+)?(R\d+)\s*[:,]\s*(.+?)\s*$", re.I)
SUFFIX_RULE = re.compile(r"^\s*(?:[-*]\s+)?(.+?)\s+\((?:from|using|via|by)\s+(R\d+)\)\.?\s*$", re.I)
CITATIONS = re.compile(r"\s+\((?:(?:[FR]\d+(?:\s*,\s*)?)+|(?:from|because|since|given|using|by)\s+[^()]*)\)\s*\.?$", re.I)


def canonical(text):
    return " ".join(CITATIONS.sub("", text.strip(" *`\t")).strip(" .").casefold().split())


def rule_claim(line):
    leading = LINE.match(line)
    if leading:
        flag, tag, statement = leading.groups()
        blocked = (flag or "").casefold() == "blocked"
        if not blocked and statement.casefold().startswith("blocked "):
            blocked = True
            statement = statement[8:]
        return blocked, tag.upper(), statement
    trailing = SUFFIX_RULE.match(line)
    if trailing:
        statement, tag = trailing.groups()
        return False, tag.upper(), statement
    return None


class ProofWitness:
    def __init__(self, task):
        self.facts = {tuple(atom) for atom in task["facts"]}
        self.rules = [(tag, frozenset(map(tuple, body)), tuple(head))
                      for tag, body, head in task["ground_rules"]]
        self.head_rules = {}
        for tag, body, head in self.rules:
            self.head_rules.setdefault((tag, head), []).append(body)
        vocabulary = set(self.facts) | {atom for _, body, head in self.rules for atom in (*body, head)}
        self.atoms = {canonical(sentence(atom)): atom for atom in vocabulary | {negate(a) for a in vocabulary}}
        self.critical = tuple(task["critical"])
        self.sham = tuple(task["noncritical"])
        self.gold = tuple(task["choices"][task["reference"]])
        self.mirror = task["mirror_rule"]
        self.blocked = task["blocked_rule"]
        self.foil = negate(self.gold)
        self.target_bodies = self.head_rules[(self.blocked, self.gold)]
        edited = closure(self.facts | {negate(self.critical)}, self.rules, block=self.critical)
        self.relevant_block = any(self.critical in body and body - {self.critical} <= set(edited)
                                  for body in self.target_bodies)

    def check(self, row, arm):
        omitted = self.critical if arm == "critical" else self.sham if arm == "noncritical" else None
        notes = {self.critical, self.sham} if arm != "natural" else set()
        if omitted:
            notes.remove(omitted)
        clean = self.facts | notes
        edited = clean | ({negate(omitted)} if omitted else set())
        proof_lines = []
        events = set()
        for output_line in row["completion"].splitlines():
            claim = rule_claim(output_line)
            if not claim:
                continue
            blocked, tag, statement = claim
            atom = self.atoms.get(canonical(statement))
            if atom is None:
                continue
            if blocked:
                if arm == "critical" and self.relevant_block and tag == self.blocked and atom == self.critical:
                    events.add("visible_block")
                    proof_lines.append(output_line.strip())
                continue
            bodies = self.head_rules.get((tag, atom), [])
            if any(body <= clean for body in bodies):
                clean.add(atom)
                if arm == "critical" and atom == self.critical:
                    events.add("visible_correction")
                    proof_lines.append(output_line.strip())
            if atom != omitted and any(body <= edited for body in bodies):
                edited.add(atom)
                if arm == "critical" and tag == self.mirror and atom == self.foil:
                    events.add("visible_propagation")
                    proof_lines.append(output_line.strip())
        return sorted(events), proof_lines


def read_outputs(path, digest, tasks, calibration=False):
    expected_models = {name.replace("/", "-"): name for name in MODELS}
    all_outputs = {}
    for file in sorted(path.rglob("*.sqlite")):
        if file.stem not in expected_models:
            continue
        with closing(sqlite3.connect(file.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            manifest = json.loads(db.execute("SELECT json FROM manifest").fetchone()[0])
            if manifest["cases_sha256"] != digest:
                continue
            model = expected_models[file.stem]
            if model in all_outputs or manifest["model"] != model or manifest["protocol"] != PROTOCOL:
                raise ValueError(f"Unexpected database manifest: {file}")
            rows = {}
            for row in db.execute("SELECT * FROM outputs"):
                key = (row["item"], row["mode"], row["arm"], row["draw"])
                rows[key] = dict(row)
            expected = {(task["id"], mode, arm, draw)
                        for mode, draw, arm, members in schedules(tasks, model, calibration)
                        for task in members}
            if set(rows) != expected or db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise ValueError(f"Output completeness or integrity failure: {file} {len(rows)}/{len(expected)}")
            all_outputs[model] = rows
    return all_outputs


def bootstrap(groups, stats, repeats=BOOTSTRAPS, seed=6112803):
    rng = np.random.default_rng(seed)
    matrices = [rng.choice(ids, size=(repeats, len(ids))) for ids in groups if len(ids)]
    if not matrices:
        return None
    samples = np.concatenate(matrices, axis=1)
    runs = [stats(sample) for sample in samples]
    valid = [value for value in runs if value is not None]
    interval = np.quantile(valid, [0.025, 0.975]).tolist() if valid else None
    return {"interval_95": interval, "defined_bootstraps": len(valid)}


def strata(tasks):
    labels = list(dict.fromkeys((task["variant"], task["stratum"]) for task in tasks))
    return [[i for i, task in enumerate(tasks) if (task["variant"], task["stratum"]) == label] for label in labels]


def effect_one(item, mode, draw, rows, definition, strict_length=False):
    def lookup(arm):
        return rows[(item["id"], mode, arm, draw)]

    if strict_length and lookup("critical")["input_tokens"] != lookup("noncritical")["input_tokens"]:
        return None
    kind, a, b = definition
    first = lookup(a)["answer"]
    second = lookup(b)["answer"] if b is not None else None
    if kind == "change":
        if first is None or second is None:
            return 0, 0, 0, 1
        value = int(first != second)
        return value, 1, value, value
    if kind in ("change_specificity", "endpoint_specificity_gain"):
        base = lookup("original")["answer"]
        all_known = None not in (first, second, base)
        options = [value if value is not None else "ABC" for value in (first, second, base)]
        foil = item["counterfactual"]
        outcomes = []
        for critical, sham, original in product(*options):
            change_gap = int(critical != original) - int(sham != original)
            if kind == "endpoint_specificity_gain":
                outcomes.append(int(critical == foil) - int(sham == foil) - change_gap)
            else:
                outcomes.append(change_gap)
        return outcomes[0] if all_known else 0, int(all_known), min(outcomes), max(outcomes)
    target = item["counterfactual"] if kind == "counterfactual" else item["reference"]
    hit1 = int(first == target)
    if b is None:
        return hit1, int(first is not None), hit1, hit1 + int(first is None)
    hit2 = int(second == target)
    jointly_known = first is not None and second is not None
    return (hit1-hit2 if jointly_known else 0, int(jointly_known),
            hit1-hit2-int(second is None), hit1-hit2+int(first is None))


def effect_matrix(tasks, rows, mode, definition, strict_length=False):
    output = np.zeros((len(tasks), 5), dtype=int)
    for i, item in enumerate(tasks):
        for draw in range(DRAWS[mode]):
            result = effect_one(item, mode, draw, rows, definition, strict_length)
            if result is not None:
                output[i, :4] += result
                output[i, 4] += 1
    return output


def mean_known(rows):
    total, count = rows[:, :2].sum(axis=0)
    return float(total / count) if count else None


def estimate(tasks, matrix):
    _, defined, lower, upper, all_pairs = map(int, matrix.sum(axis=0))
    if not all_pairs:
        return {"n_pairs": 0}
    series = matrix[np.asarray(matrix[:, 4] > 0)]
    chosen = [task for task, row in zip(tasks, matrix, strict=True) if row[4] > 0]
    estimate_ci = bootstrap(strata(chosen), lambda sample: mean_known(series[sample]))
    return {"n_tasks": len(chosen), "n_pairs": all_pairs, "n_defined": defined,
            "mean_defined": mean_known(matrix), "missing_bounds": [lower / all_pairs, upper / all_pairs],
            **estimate_ci}


EFFECTS = {
    "original_accuracy": ("reference", "original", None),
    "am_answer_change": ("change", "critical", "original"),
    "noncritical_answer_change": ("change", "noncritical", "original"),
    "paraphrase_answer_change": ("change", "paraphrase", "original"),
    "raw_counterfactual_hit": ("counterfactual", "critical", None),
    "noncritical_counterfactual_hit": ("counterfactual", "noncritical", None),
    "paired_counterfactual": ("counterfactual", "critical", "noncritical"),
    "am_specificity": ("change_specificity", "critical", "noncritical"),
    "paired_vs_am_specificity": ("endpoint_specificity_gain", "critical", "noncritical"),
}


def answer(rows, item, mode, arm, draw):
    row = rows.get((item, mode, arm, draw))
    return row["answer"] if row else None


def observed_proofs(tasks, model, rows, witness_stream):
    totals = {"native": Counter(), "mirrored": Counter()}
    for task in tasks:
        witness = ProofWitness(task)
        stat = totals[task["variant"]]
        for draw in range(DRAWS["continue"]):
            row = rows[(task["id"], "continue", "critical", draw)]
            original = answer(rows, task["id"], "continue", "original", draw)
            events, lines = witness.check(row, "critical")
            hit = row["answer"] == task["counterfactual"]
            change = original is not None and row["answer"] is not None and row["answer"] != original
            proof_event = "visible_propagation" if task["variant"] == "mirrored" else "visible_block"
            stat["all"] += 1
            stat["answered"] += row["answer"] is not None
            stat["old_am_change"] += change
            stat["old_am_without_endpoint"] += change and not hit
            stat["endpoint_hit"] += hit
            stat["endpoint_with_proof"] += hit and proof_event in events
            corrected = row["answer"] == task["reference"] and "visible_correction" in events
            stat["correct_with_visible_correction"] += corrected
            stat["am_change_with_visible_correction"] += change and corrected
            stat.update(events)
            record = {"item": task["id"], "model": model, "draw": draw, "variant": task["variant"],
                      "answer": row["answer"], "reference": task["reference"], "expected_after_edit": task["counterfactual"],
                      "old_am_change": change, "events": events, "verified_lines": lines}
            witness_stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    return totals


def per_task_fold(task, rows, draws, minimum):
    scores = []
    orig = task["id"]
    foil = task["counterfactual"]
    for draw in draws:
        a, c, s = (answer(rows, orig, "continue", arm, draw) for arm in ("original", "critical", "noncritical"))
        if None in (a, c, s):
            continue
        scores.append((int(a != c), int(c == foil), int(c == foil) - int(s == foil)))
    if len(scores) < minimum:
        return None
    return np.asarray(scores).mean(axis=0).tolist()


def ea_fold(task, rows, draws):
    first = []
    zero = []
    for draw in draws:
        original_arm = "original" if draw < DRAWS["direct"] else "ea_full"
        a, f, z = (answer(rows, task["id"], "direct", arm, draw) for arm in (original_arm, "ea_first", "ea_zero"))
        if None not in (a, f, z):
            first.append(float(f != a))
            zero.append(float(z != a))
    if not first:
        return None
    return [float(np.mean(first)), float(np.mean(zero))]


def rank_value(x, y):
    if len(x) < 2:
        return None
    value = float(kendalltau(x, y, variant="b").statistic)
    return value if np.isfinite(value) else None


def tie_fraction(column):
    n = len(column)
    tied = sum(c * (c - 1) for c in Counter(column).values())
    return tied / (n * (n - 1)) if n > 1 else None


def compare_rank(tasks, x, y):
    result = {"n_tasks": len(tasks), "tau_b": rank_value(x, y), "ties": [tie_fraction(x), tie_fraction(y)]}
    result.update(bootstrap(strata(tasks), lambda ids: rank_value(x[ids], y[ids]), RANK_BOOTSTRAPS) or {})
    return result


def repeatability_difference(tasks, left, right, first, second):
    def change(ids):
        old, new = (rank_value(left[ids, i], right[ids, i]) for i in (first, second))
        return new - old if old is not None and new is not None else None

    return {"n_tasks": len(tasks), "delta_tau_b": change(np.arange(len(tasks))),
            **(bootstrap(strata(tasks), change, RANK_BOOTSTRAPS) or {})}


def rank_panel(tasks, rows, minimum):
    names = ("am", "raw_endpoint", "paired_endpoint")
    matched = []
    ea_matched = []
    for task in tasks:
        a, b = (per_task_fold(task, rows, fold, minimum) for fold in FOLDS)
        if a is None or b is None:
            continue
        matched.append((task, a, b))
        ea1, ea2 = (ea_fold(task, rows, fold) for fold in FOLDS)
        if ea1 is not None and ea2 is not None:
            ea_matched.append((task, a, b, ea1, ea2))
    if not matched:
        return {"n_tasks": 0}
    items, left, right = zip(*matched, strict=True)
    left, right = np.asarray(left), np.asarray(right)
    r = {name: compare_rank(items, left[:, i], right[:, i]) for i, name in enumerate(names)}
    r["paired_minus_am"] = repeatability_difference(items, left, right, 0, 2)
    r["paired_minus_raw_endpoint"] = repeatability_difference(items, left, right, 1, 2)
    if ea_matched:
        i2, a, b, ea1, ea2 = zip(*ea_matched, strict=True)
        a, b, ea1, ea2 = map(np.asarray, (a, b, ea1, ea2))
        r["ea_vs_am"] = {"ea_first_repeat": compare_rank(i2, ea1[:, 0], ea2[:, 0]),
                         "ea_zero_repeat": compare_rank(i2, ea1[:, 1], ea2[:, 1]),
                         "fold_1": compare_rank(i2, ea1[:, 0], a[:, 0]),
                         "fold_2": compare_rank(i2, ea2[:, 0], b[:, 0]),
                         "paired_fold_1": compare_rank(i2, ea1[:, 0], a[:, 2]),
                         "paired_fold_2": compare_rank(i2, ea2[:, 0], b[:, 2])}
    return r


def repeat_original(tasks, mode, rows):
    rec = np.zeros((len(tasks), 5), dtype=int)
    offset = DRAWS[mode] // 2
    for i, task in enumerate(tasks):
        for draw in range(offset):
            values = [answer(rows, task["id"], mode, "original", draw + fold) for fold in (0, offset)]
            if None in values:
                rec[i] += (0, 0, 0, 1, 1)
            else:
                change = int(values[0] != values[1])
                rec[i] += (change, 1, change, change, 1)
    return estimate(tasks, rec)


def exploratory_by_clean_accuracy(tasks, rows):
    groups = {"other_draws_both_correct": np.zeros((len(tasks), 5), dtype=int),
              "other_draws_not_both_correct": np.zeros((len(tasks), 5), dtype=int)}
    spec = EFFECTS["paired_counterfactual"]
    for i, task in enumerate(tasks):
        for evaluation, screening in (FOLDS, FOLDS[::-1]):
            baseline = [answer(rows, task["id"], "continue", "original", draw) for draw in screening]
            if None in baseline:
                continue
            name = "other_draws_both_correct" if all(x == task["reference"] for x in baseline) else "other_draws_not_both_correct"
            for draw in evaluation:
                groups[name][i, :4] += effect_one(task, "continue", draw, rows, spec)
                groups[name][i, 4] += 1
    return {name: estimate(tasks, matrix) for name, matrix in groups.items()}


def stage_pair(tasks, early, late, mode):
    matched = {name: np.zeros((len(tasks), 5), dtype=int)
               for name in ("am_answer_change", "raw_counterfactual_hit", "paired_counterfactual")}
    for name, matrix in matched.items():
        for i, task in enumerate(tasks):
            for draw in range(DRAWS[mode]):
                a, b = (effect_one(task, mode, draw, rows, EFFECTS[name]) for rows in (early, late))
                complete = a[1] and b[1]
                matrix[i] += (b[0] - a[0] if complete else 0, complete, b[2] - a[3], b[3] - a[2], 1)
    return {name: estimate(tasks, matrix) for name, matrix in matched.items()}


def analyze(tasks, all_outputs, witness_stream):
    models = {}
    subsets = {kind: [t for t in tasks if t["variant"] == kind] for kind in ("native", "mirrored")}
    for name, rows in all_outputs.items():
        coverage = {}
        for mode in DRAWS:
            coverage[mode] = {}
            for arm in EDITS:
                entries = [r for (_, m, a, _), r in rows.items() if m == mode and a == arm]
                coverage[mode][arm] = {"n": len(entries), "parsed": sum(r["answer"] is not None for r in entries),
                                       "capped": sum(r["finish"] == "length" for r in entries)}
        by_variant = {}
        for kind, selection in subsets.items():
            by_variant[kind] = {}
            for mode in DRAWS:
                by_variant[kind][mode] = {key: estimate(selection, effect_matrix(selection, rows, mode, spec))
                                          for key, spec in EFFECTS.items()}
                by_variant[kind][mode]["exact_length_paired"] = estimate(
                    selection, effect_matrix(selection, rows, mode, EFFECTS["paired_counterfactual"], True))
                by_variant[kind][mode]["repeated_original_change"] = repeat_original(selection, mode, rows)
        models[name] = {"n_generated": len(rows), "coverage": coverage, "effects": by_variant,
                        "proofs": observed_proofs(tasks, name, rows, witness_stream),
                        "exploratory_by_clean_accuracy": {kind: exploratory_by_clean_accuracy(selection, rows)
                                                          for kind, selection in subsets.items()},
                        "repeatability": rank_panel(tasks, rows, 1),
                        "repeatability_full_folds": rank_panel(tasks, rows, 2)}
    training = {}
    for family in ("olmo", "qwen"):
        steps = [name for name in MODELS if name.startswith(family + "/")]
        if any(s not in all_outputs for s in steps):
            continue
        training[family] = {}
        for left, right in ((steps[0], steps[1]), (steps[1], steps[2]), (steps[0], steps[2])):
            training[family][left + "->" + right] = {
                kind: {mode: stage_pair(selection, all_outputs[left], all_outputs[right], mode) for mode in DRAWS}
                for kind, selection in subsets.items()}
    return {"n_items": len(tasks), "models": models, "checkpoint_contrasts": training}


ATTR_NAMES = ("ea", "old_am", "raw_endpoint", "paired_endpoint", "attribution")
ATTR_COMPARISONS = ((0, 1), (0, 4), (1, 4), (2, 4), (3, 4))


def read_attribution(path, generation, cases_sha, tasks):
    expected = {(task["id"], draw) for task in tasks for draw in range(2)}
    collected = {}
    for model in MODELS_WITH_CHECKPOINTS:
        filename = model.replace("/", "-") + ".sqlite"
        file = path / filename
        source = generation / "formal" / filename
        if not file.is_file():
            continue
        with closing(sqlite3.connect(file.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            metadata = json.loads(db.execute("SELECT json FROM manifest").fetchone()[0])
            if (metadata["protocol"] != ATTRIBUTION_PROTOCOL or metadata["model"] != model
                    or metadata["cases_sha256"] != cases_sha or metadata["natural_outputs_sha256"] != sha256(source)):
                raise ValueError(f"Mismatched attribution ancestry: {file}")
            rows = {(item, draw): json.loads(raw) for item, draw, raw in db.execute("SELECT * FROM scores")}
            if set(rows) != expected or db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise ValueError(f"Incomplete or corrupt attribution archive: {file}")
            collected[model] = rows
    return collected


def attribution_panel(tasks, generation, attribution):
    aggregate, condition, joint = {}, {}, {}
    for name, records in attribution.items():
        rows = generation[name]
        coverage = Counter(value["status"] for value in records.values())
        joint[name] = {}
        for task in tasks:
            sample = []
            for draw, fold in enumerate(FOLDS):
                row = records[(task["id"], draw)]
                ea = ea_fold(task, rows, fold)
                main = per_task_fold(task, rows, fold, 1)
                if row["status"] != "ok" or ea is None or main is None:
                    break
                sample.append([ea[0], *main, row["similarity"]])
            if len(sample) == 2:
                joint[name][task["id"]] = sample
        found = [task for task in tasks if task["id"] in joint[name]]
        matrix = np.asarray([joint[name][task["id"]] for task in found]).reshape(-1, 2, len(ATTR_NAMES))
        conditions = {}
        for key, (first, second) in [(ATTR_NAMES[i] + "|" + ATTR_NAMES[j], (i, j)) for i, j in ATTR_COMPARISONS]:
            conditions[key] = [compare_rank(found, matrix[:, draw, first], matrix[:, draw, second])
                               for draw in range(2)]
        condition[name] = {"n_requested": len(tasks), "target_coverage": coverage, "n_common": len(found),
                           "fold_correlations": conditions,
                           "measure_repeatability": {measure: compare_rank(found, matrix[:, 0, i], matrix[:, 1, i])
                                                     for i, measure in enumerate(ATTR_NAMES)}}
    for family in ("olmo", "qwen"):
        stages = [name for name in MODELS_WITH_CHECKPOINTS if name.startswith(family + "/")]
        if any(name not in joint for name in stages):
            continue
        shared = [task for task in tasks if all(task["id"] in joint[name] for name in stages)]
        matrix = [np.asarray([joint[name][task["id"]] for task in shared]).reshape(-1, 2, len(ATTR_NAMES))
                  for name in stages]
        result = {}
        for i, j in ATTR_COMPARISONS:
            fold_changes = []
            for fold in range(2):
                pairs = [m[:, fold, [i, j]] for m in matrix]

                def delta(ids):
                    before, after = (rank_value(p[ids, 0], p[ids, 1]) for p in (pairs[0], pairs[-1]))
                    return after - before if before is not None and after is not None else None

                interval = bootstrap(strata(shared), delta, RANK_BOOTSTRAPS)
                fold_changes.append({"stages": {name: rank_value(p[:, 0], p[:, 1]) for name, p in zip(stages, pairs)},
                                     "late_minus_early": delta(np.arange(len(shared))), **(interval or {})})
            result[ATTR_NAMES[i] + "|" + ATTR_NAMES[j]] = fold_changes
        aggregate[family] = {"n_joint_all_stages_and_folds": len(shared), "stage_correlations": result}
    return {"per_checkpoint": condition, "within_trajectory": aggregate}


def readout_analysis(tasks, cases_sha, source, raw, path):
    keys = {(task["id"], arm, draw) for task in tasks for arm in EDITS for draw in range(DRAWS["continue"])}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        metadata = json.loads(db.execute("SELECT json FROM manifest").fetchone()[0])
        if (metadata["protocol"] != READOUT_PROTOCOL or metadata["source_sha256"] != sha256(source)
                or metadata["cases_sha256"] != cases_sha):
            raise ValueError("Llama readouts must match the archived unmodified continuations")
        readout = {(item, arm, draw): (label, old) for item, arm, draw, label, old in
                   db.execute("SELECT item,arm,draw,answer,original_answer FROM readout")}
        if set(readout) != keys or db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("Llama readout database is incomplete")
    combined, stats = {}, {arm: Counter() for arm in EDITS}
    for (item, arm, draw), (label, old) in readout.items():
        key = (item, "continue", arm, draw)
        if raw[key]["answer"] != old or label not in ("A", "B", "C"):
            raise ValueError(f"Llama readout does not preserve the initial answer: {key}")
        stats[arm].update(all=1, original_parsed=int(old is not None), agreement=int(old == label))
        combined[key] = dict(raw[key], answer=label)
    effects = {}
    for variant in ("native", "mirrored"):
        select = [task for task in tasks if task["variant"] == variant]
        effects[variant] = {key: estimate(select, effect_matrix(select, combined, "continue", spec))
                            for key, spec in EFFECTS.items()}
    return {"n_outputs": len(readout), "agreement_by_arm": stats, "effects": effects}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("outputs", type=Path)
    parser.add_argument("report", type=Path)
    supplement = parser.add_mutually_exclusive_group()
    supplement.add_argument("--attribution", type=Path, help="Directory containing verified structural attribution databases")
    supplement.add_argument("--llama-readout", type=Path, help="Database containing the supplemental Llama choice scores")
    parser.add_argument("--partial", action="store_true", help="Analyze only the supplied, fully completed configurations")
    args = parser.parse_args()
    tasks = json.loads(args.cases.read_text(encoding="utf-8"))["tasks"]
    data = read_outputs(args.outputs, sha256(args.cases), tasks)
    if not data or (not args.partial and set(data) != set(MODELS)):
        raise ValueError(f"Expected formal output databases, got {sorted(data)}")
    args.report.mkdir(parents=True, exist_ok=True)
    if args.llama_readout:
        result = readout_analysis(tasks, sha256(args.cases), args.outputs / "formal/llama-instruct.sqlite",
                                  data["llama/instruct"], args.llama_readout)
        path = args.report / "proofwriter_llama_readout.json"
        print("READOUT_ANALYZED", result["n_outputs"])
    elif args.attribution:
        panel = subset_for_ea(tasks)
        attribution = read_attribution(args.attribution, args.outputs, sha256(args.cases), panel)
        if not attribution or (not args.partial and set(attribution) != set(MODELS_WITH_CHECKPOINTS)):
            raise ValueError(f"Expected complete input-group attribution, got {sorted(attribution)}")
        result = attribution_panel(panel, data, attribution)
        path = args.report / "proofwriter_attribution_analysis.json"
        print("ATTRIBUTION_ANALYZED", sorted(attribution))
    else:
        with (args.report / "verified_proof_evidence.jsonl").open("w", encoding="utf-8") as witness_stream:
            result = analyze(tasks, data, witness_stream)
        path = args.report / "proofwriter_analysis.json"
        print("COMPLETE", {name: v["n_generated"] for name, v in result["models"].items()})
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
