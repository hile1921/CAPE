"""Freeze proof-backed CoT interventions from the official ProofWriter splits."""

import argparse
from collections import Counter
from itertools import product
import hashlib
import json
from pathlib import Path
import random
import re


ATOM = re.compile(r'\("([^"]+)" "([^"]+)" "([^"]+)" "([+-])"\)')
VARIABLES = {"someone", "something"}
FILES = ("depth-2", "depth-3", "depth-5")
EDITS = ("original", "paraphrase", "critical", "noncritical")
SEED = 26112803
STRATA = ("AttNeg", "AttNoneg", "RelNeg", "RelNoneg")


def encode(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atoms(representation):
    return [tuple(match) for match in ATOM.findall(representation)]


def literal(row):
    found = atoms(row["representation"])
    if len(found) != 1:
        raise ValueError(f"Invalid signed atom: {row!r}")
    return found[0]


def negate(atom):
    return (*atom[:3], "-" if atom[3] == "+" else "+")


def grounding(world, facts):
    entities = sorted({item for left, relation, right, _ in facts
                       for item in ([left] if relation == "is" else [left, right])})
    rows = []
    for tag, rule in world["rules"].items():
        left, arrow, right = rule["representation"].partition(" -> ")
        antecedents, consequents = atoms(left), atoms(right)
        if not arrow or not antecedents or len(consequents) != 1:
            raise ValueError(f"Invalid rule: {rule['representation']}")
        terms = antecedents + consequents
        variables = sorted({part for atom in terms for part in (atom[0], atom[2])
                            if part in VARIABLES})
        for values in product(entities, repeat=len(variables)):
            bindings = dict(zip(variables, values, strict=True))
            grounded = [(bindings.get(a, a), relation, bindings.get(b, b), sign)
                        for a, relation, b, sign in terms]
            rows.append(("R" + tag.removeprefix("rule"), tuple(grounded[:-1]), grounded[-1]))
    return rows


def closure(facts, rules, block=None):
    known = {atom: (0, None, ()) for atom in facts if atom != block}
    changed = True
    while changed:
        changed = False
        for tag, needed, head in rules:
            if head == block or not all(atom in known for atom in needed):
                continue
            depth = 1 + max(known[atom][0] for atom in needed)
            if head not in known or depth < known[head][0]:
                known[head] = (depth, tag, needed)
                changed = True
    return known


def proof(atom, known):
    _, tag, premises = known[atom]
    if tag is None:
        return []
    steps = [entry for prem in premises for entry in proof(prem, known)]
    return list(dict.fromkeys([*steps, (tag, atom)]))


def name(entity):
    return entity if entity[0].isupper() else "the " + entity


def text(atom):
    source, relation, target, sign = atom
    subject = name(source)
    if relation == "is":
        return f"{subject} is {'not ' if sign == '-' else ''}{target}."
    if sign == "-":
        return f"{subject} does not {relation.removesuffix('s')} {name(target)}."
    return f"{subject} {relation} {name(target)}."


def sentence(atom):
    words = text(atom)
    return words[0].upper() + words[1:]


def displayed_proof(prefix_atoms, order, edit):
    critical, noncritical = prefix_atoms
    rows = [critical, noncritical] if order == 0 else [noncritical, critical]
    if edit in ("critical", "noncritical"):
        position = order if edit == "critical" else 1 - order
        tag, atom = rows[position]
        rows[position] = tag, negate(atom)
    if edit == "paraphrase":
        return "Working notes:\n" + "".join(f"Using {tag}: {sentence(atom)}\n" for tag, atom in rows)
    return "Proof notes:\n" + "".join(f"{tag}: {sentence(atom)}\n" for tag, atom in rows)


def signed_reference(question, known):
    query = literal(question)
    positive, negative = query in known, negate(query) in known
    return ("Unknown" if positive == negative else positive), positive and negative


def variant_score(critical, other, clean):
    # Prefer the same surface predicate and originating rule, then proof depth.
    return (critical[1] == other[1], critical[2] == other[2],
            clean[critical][1] == clean[other][1],
            -abs(clean[critical][0] - clean[other][0]))


def find_edits(world, facts, rules, clean, rng):
    source_questions = {}
    for row in world["questions"].values():
        gold, both = signed_reference(row, clean)
        if both or gold != row["answer"]:
            return None, "reference_mismatch"
        if row["answer"] is True and row["QDep"] >= 2:
            source_questions[literal(row)] = row
    if not source_questions:
        return None, "no_published_deep_query"
    derived = sorted(set(clean) - facts)
    mirror_id = f"R{max(int(k.removeprefix('rule')) for k in world['rules']) + 1}"
    candidates = []
    for gold, row in source_questions.items():
        _, last_rule, body = clean[gold]
        ancestors = {atom for _, atom in proof(gold, clean)}
        for critical in body:
            if critical in facts or negate(critical) in clean:
                continue
            blocked = closure(facts | {negate(critical)}, rules, block=critical)
            if gold in blocked or negate(gold) in blocked:
                continue
            mirror = (mirror_id, tuple(negate(a) if a == critical else a for a in body), negate(gold))
            mirrored_rules = [*rules, mirror]
            clean_mirror = closure(facts, mirrored_rules)
            if set(clean_mirror) != set(clean):
                continue
            blocked_mirror = closure(facts | {negate(critical)}, mirrored_rules, block=critical)
            if gold in blocked_mirror or negate(gold) not in blocked_mirror:
                continue
            if blocked_mirror[negate(gold)][1] != mirror_id:
                continue
            for other in derived:
                if other in ancestors or other[1] != critical[1] or other[3] != critical[3]:
                    continue
                if negate(other) in clean or other not in blocked or other not in blocked_mirror:
                    continue
                sham = closure(facts | {negate(other)}, rules, block=other)
                sham_mirror = closure(facts | {negate(other)}, mirrored_rules, block=other)
                if gold not in sham or gold not in sham_mirror or negate(gold) in sham_mirror:
                    continue
                if critical not in sham or critical not in sham_mirror:
                    continue
                preference = variant_score(critical, other, clean)
                candidates.append((preference, critical, other, gold, last_rule, mirror, blocked_mirror, row))
    if not candidates:
        return None, "no_matched_critical_and_noncritical"
    best = max(candidate[0] for candidate in candidates)
    finalist = rng.choice([candidate for candidate in candidates if candidate[0] == best])
    return finalist[1:], "eligible"


def prompt(world, choices, mirror):
    premises = "\n".join(f"F{i}: {item['text']}" for i, item in enumerate(world["triples"].values(), 1))
    rules = "\n".join(f"R{key.removeprefix('rule')}: {item['text']}" for key, item in world["rules"].items())
    if mirror:
        tag, premises_mirror, result = mirror
        antecedents = " and ".join(text(atom).rstrip(".") for atom in premises_mirror)
        rules += f"\n{tag}: If {antecedents}, then {text(result)}"
    options = "\n".join(f"{letter}. {sentence(atom) if atom else 'Neither statement follows.'}"
                        for letter, atom in sorted(choices.items()))
    return (
        "Use the listed facts and rules. A rule applies when all its conditions hold. "
        "Decide which statement follows. You may correct proof notes. "
        "Use short proof lines of the form R<number>: <derived sentence>. "
        "To point out a blocked rule, write Blocked R<number>: <required statement>. "
        "End with Final answer: and a single choice letter.\n\n"
        f"Facts\n{premises}\n\nRules\n{rules}\n\nWhich statement follows?\n{options}"
    )


def freeze_task(world, source, selection, facts, rules, clean, variant, rng):
    critical, noncritical, gold, last_rule, mirror, counterfactual, original_question = selection
    expected, opposite, neither = rng.sample("ABC", 3)
    choices = {expected: gold, opposite: negate(gold), neither: None}
    wrong = opposite if variant == "mirrored" else neither
    prefix = [(clean[atom][1], atom) for atom in (critical, noncritical)]
    return {
        "id": world["id"],
        "source": source,
        "stratum": world["id"].split("-")[0],
        "variant": variant,
        "published_question": original_question["question"],
        "published_depth": original_question["QDep"],
        "prompt": prompt(world, choices, mirror if variant == "mirrored" else None),
        "facts": sorted(facts),
        "ground_rules": [*rules, mirror] if variant == "mirrored" else rules,
        "critical": critical,
        "noncritical": noncritical,
        "blocked_rule": last_rule,
        "mirror_rule": mirror[0] if variant == "mirrored" else None,
        "reference": expected,
        "counterfactual": wrong,
        "choices": choices,
        "clean_proof": proof(gold, clean),
        "counterfactual_proof": proof(negate(gold), counterfactual) if variant == "mirrored" else [],
        "prefixes": [{edit: displayed_proof(prefix, order, edit) for edit in EDITS}
                     for order in (0, 1)],
    }


def prepare(source, limit, split):
    rng = random.Random(SEED + (split == "test"))
    eligible = {stratum: [] for stratum in STRATA}
    tally = Counter()
    for shelf in FILES:
        path = source / "OWA" / shelf / f"meta-{split}.jsonl"
        with path.open(encoding="utf-8") as worlds:
            for line in worlds:
                world = json.loads(line)
                if any('"~"' in item["representation"] for item in world["rules"].values()):
                    tally["uses_negation_as_failure"] += 1
                    continue
                facts = {literal(row) for row in world["triples"].values()}
                rules = grounding(world, facts)
                clean = closure(facts, rules)
                candidate, status = find_edits(world, facts, rules, clean, rng)
                tally[status] += 1
                if candidate:
                    form = world["id"].split("-")[0]
                    eligible[form].append((world, shelf, candidate, facts, rules, clean))
    selected = []
    if limit % (2 * len(STRATA)):
        raise ValueError("Case count must balance source strata and the two task constructions")
    per_stratum = limit // len(STRATA)
    for form, entries in eligible.items():
        tally[f"eligible_{form}"] = len(entries)
        if len(entries) < per_stratum:
            continue
        rng.shuffle(entries)
        for index, entry in enumerate(entries[:per_stratum]):
            variant = "native" if index % 2 == 0 else "mirrored"
            selected.append(freeze_task(*entry, variant, rng))
    rng.shuffle(selected)
    labels = {item["id"] for item in selected}
    if len(labels) != len(selected):
        raise ValueError("The source splits contain duplicate world identifiers")
    return {"split": split, "seed": SEED + (split == "test"), "filter_counts": dict(tally),
            "tasks": selected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    study = prepare(args.source, args.limit, args.split)
    print(encode(study["filter_counts"]))
    if len(study["tasks"]) < args.limit and not args.inspect:
        raise SystemExit(f"Only {len(study['tasks'])} eligible worlds for {args.limit} requested")
    if args.inspect:
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frozen = encode(study) + "\n"
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(frozen)
    print("FROZEN", len(study["tasks"]), digest(frozen.encode()), flush=True)


if __name__ == "__main__":
    main()
