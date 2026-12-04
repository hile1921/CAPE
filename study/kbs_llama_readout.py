"""Read a final label from every saved Llama continuation with a common suffix."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from prepare_kbs_proofwriter import EDITS, encode
from run_kbs_proofwriter import FINAL, FINAL_PREFIX, SOLE, Runner, cached_model, prefix, sha256, stable_batches


PROTOCOL = "20261128-proofwriter-llama-readout-v1"


def rationale(completion):
    first_label = FINAL.search(completion)
    if first_label:
        return completion[:first_label.start()].rstrip()
    if SOLE.fullmatch(completion):
        return ""
    return completion.rstrip()


def read_scores(runner, rows, label_ids):
    torch = runner.torch
    batched = runner.tokenizer.pad({"input_ids": rows}, padding=True, return_tensors="pt").to("cuda:0")
    positions = (batched.attention_mask.cumsum(dim=1) - 1).clamp_min(0)
    with torch.inference_mode():
        out = runner.model(**batched, position_ids=positions, use_cache=False, logits_to_keep=1).logits[:, -1]
        scores = torch.softmax(out[:, label_ids].float(), dim=1)
    return scores.cpu().tolist()


def run(args):
    tasks = json.loads(args.cases.read_text(encoding="utf-8"))["tasks"]
    items = {task["id"]: task for task in tasks}
    with closing(sqlite3.connect(args.formal.resolve().as_uri() + "?mode=ro", uri=True)) as source:
        source_meta = json.loads(source.execute("SELECT json FROM manifest").fetchone()[0])
        if source_meta["model"] != "llama/instruct" or source_meta["cases_sha256"] != sha256(args.cases):
            raise ValueError("Llama database and frozen cases do not match")
        originals = source.execute("SELECT item,arm,draw,answer,completion FROM outputs WHERE mode='continue' "
                                   "ORDER BY draw,arm,item").fetchall()
    expected = {(task, arm, draw) for task in items for arm in EDITS for draw in range(4)}
    if {(row[0], row[1], row[2]) for row in originals} != expected:
        raise ValueError("Expected complete Llama continuations in all four arms")
    origin = json.loads(args.origin.read_text(encoding="utf-8"))
    model, revision = cached_model("llama/instruct", origin)
    runner = Runner(model)
    ids = [runner.tokenizer(" " + c, add_special_tokens=False).input_ids for c in "ABC"]
    if not all(len(x) == 1 for x in ids) or len({x[0] for x in ids}) != 3:
        raise ValueError("Each of the three readout labels must have one different token")
    label_ids = [x[0] for x in ids]
    meta = {"protocol": PROTOCOL, "source_sha256": sha256(args.formal), "cases_sha256": sha256(args.cases),
            "revision": revision, "candidate_tokens": label_ids, "suffix": "\n" + FINAL_PREFIX,
            "environment": runner.info}
    with closing(sqlite3.connect(args.output)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS manifest (json TEXT NOT NULL)")
        db.execute("""CREATE TABLE IF NOT EXISTS readout (
            item TEXT, arm TEXT, draw INTEGER, answer TEXT, original_answer TEXT, probs TEXT, n_context INTEGER,
            PRIMARY KEY (item, arm, draw))""")
        prior = db.execute("SELECT json FROM manifest").fetchone()
        if prior and prior[0] != encode(meta):
            raise ValueError("Cannot mix readout protocols")
        if not prior:
            db.execute("INSERT INTO manifest VALUES (?)", (encode(meta),))
            db.commit()
        done = set(db.execute("SELECT item,arm,draw FROM readout"))
        for start, batch in stable_batches(originals, 32):
            pending = [row for row in batch if row[:3] not in done]
            if not pending:
                continue
            contexts = [runner.render(items[item], prefix(items[item], arm, "continue", draw)
                                      + rationale(completion) + "\n" + FINAL_PREFIX)
                        for item, arm, draw, _, completion in pending]
            results = read_scores(runner, contexts, label_ids)
            stored = [(*row[:3], "ABC"[max(range(3), key=score.__getitem__)], row[3], encode(score), len(context))
                      for row, score, context in zip(pending, results, contexts, strict=True)]
            db.executemany("INSERT INTO readout VALUES (?,?,?,?,?,?,?)", stored)
            db.commit()
            if start % 256 == 0 or start + len(batch) == len(originals):
                print("READOUT_PROGRESS", start + len(batch), "/", len(originals), flush=True)
        if set(db.execute("SELECT item,arm,draw FROM readout")) != expected:
            raise ValueError("Readout rows are incomplete")
        n_old, agreement = db.execute("SELECT count(original_answer),sum(answer=original_answer) FROM readout").fetchone()
    print("READOUT_COMPLETE", len(expected), n_old, agreement, sha256(args.output), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("formal", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--origin", type=Path, required=True)
    run(parser.parse_args())
