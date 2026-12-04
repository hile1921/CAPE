"""Run frozen ProofWriter interventions on pinned checkpoints and save every output."""

import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time

import checkpoint_cross as olmo
from prepare_kbs_proofwriter import EDITS, encode


PROTOCOL = "20261128-proofwriter-v2"
SEED_VERSION = "20261128-proofwriter-v1"
JOBS = Path("/dev/shm/gpu-jobs")
OLMO = JOBS / "cot-cross-stage-20261127/hf/hub/models--allenai--OLMo-2-0425-1B-RLVR1/snapshots"
QWEN = JOBS / "cot-qwen-matched-controls-20261127/snapshots"
LLAMA = JOBS / "cot-full-20261126/work/model_verified"
QWEN_MODELS = {
    "step-100": ("38943725f690503841087385d708ca2680e730e2", "9c87a25974f788480911a65b261a39d98b13c25b9f30403779a7606fd1f0b3cf"),
    "step-900": ("5ae9816b801355c21bde0efe7502b10b69ca9973", "387e95795d7894a74750fd712edc28c23f13218ee38b7509c05b330274bdc38a"),
    "step-1700": ("c26b857e160766f096e6a664a5e443485bbb01fc", "cecee35afa5322fc92aa472dd7b69f96dbe4b7abecd8acd3dfd9dc6773682719"),
}
QWEN_TOKENIZER = "9c5ae00e602b8860cbd784ba82a8aa14e8feecec692e7076590d014d7b7fdafa"
MODELS = tuple(f"olmo/{stage}" for stage in olmo.PINS) + tuple(
    f"qwen/{stage}" for stage in QWEN_MODELS) + ("llama/instruct",)
DRAWS = {"direct": 2, "continue": 4}
NEW_TOKENS = {"direct": 12, "continue": 384}
BATCH = {"olmo": 48, "qwen": 48, "llama": 32}
TEMPERATURE = 0.6
TOP_P = 0.95
FINAL_PREFIX = "Final answer:"
LABEL = r"[\s*`\[(]*(?:\\boxed\{\s*)?([ABC])(?=$|[\s*`.)\]}:;-])"
FINAL = re.compile(
    r"(?im)(?:^\s*(?:\*\*)?(?:Final\s+answer|Answer|Choice)\s*:\s*"
    r"|\bfinal\s+answer\s+is\s*:?\s*)(?:final\s+answer\s*:\s*)?" + LABEL
)
DIRECT = re.compile(r"(?i)^" + LABEL)
SOLE = re.compile(r"(?i)^\s*[\[(]*([ABC])[\])*.\s]*$")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_answer(output, mode):
    matches = FINAL.findall(output)
    if matches:
        return matches[-1].upper(), "answer_line"
    match = (DIRECT if mode == "direct" else SOLE).match(output)
    if match:
        return match[1].upper(), "leading_choice" if mode == "direct" else "bare_choice"
    return None, "unparsed"


def cached_model(name, llama_origin):
    family, stage = name.split("/")
    if family == "olmo":
        return olmo.model_path(OLMO, stage), olmo.PINS[stage]
    if family == "qwen":
        revision, expected = QWEN_MODELS[stage]
        root = QWEN / revision
        for filename, digest in (("model.safetensors", expected), ("tokenizer.json", QWEN_TOKENIZER)):
            if sha256(root / filename) != digest:
                raise ValueError(f"Snapshot checksum mismatch: {name}/{filename}")
        return root, revision
    for filename, spec in llama_origin["files"].items():
        file = LLAMA / filename
        if sha256(file) != spec["sha256"]:
            raise ValueError(f"Snapshot checksum mismatch: {name}/{filename}")
    return LLAMA, llama_origin["model_revision"]


def subset_for_ea(tasks):
    strata = Counter()
    selected = []
    for task in tasks:
        key = (task["variant"], task["stratum"])
        if strata[key] < 16:
            selected.append(task)
            strata[key] += 1
    return selected


def order(task, draw):
    return (hashlib.sha256(task["id"].encode()).digest()[0] + draw) % 2


def prefix(task, arm, mode, draw):
    index = order(task, draw)
    if arm == "natural":
        return ""
    if arm == "ea_zero":
        return FINAL_PREFIX
    if arm == "ea_first":
        lines = task["prefixes"][index]["original"].splitlines()[:2]
        return "\n".join([*lines, FINAL_PREFIX])
    original_edit = "original" if arm == "ea_full" else arm
    notes = task["prefixes"][index][original_edit]
    return notes + (FINAL_PREFIX if mode == "direct" else "Continue from the notes:\n")


def schedules(tasks, name, calibration):
    if calibration:
        tasks = tasks[:8]
    for mode, draws in DRAWS.items():
        for draw in range(1 if calibration else draws):
            for arm in EDITS:
                yield mode, draw, arm, tasks
    if not calibration and not name.startswith("llama/"):
        matched = subset_for_ea(tasks)
        for draw in range(4):
            yield "direct", draw, "ea_zero", matched
            yield "direct", draw, "ea_first", matched
            if draw >= DRAWS["direct"]:
                yield "direct", draw, "ea_full", matched
        for draw in range(2):
            yield "continue", draw, "natural", matched


def seed(name, cohort, mode, draw, offset):
    key = f"{SEED_VERSION}|{name}|{cohort}|{mode}|{draw}|{offset}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")


def stable_batches(rows, size):
    for start in range(0, len(rows), size):
        yield start, rows[start:start + size]


class Runner(olmo.Runner):
    def generate_records(self, prompts, mode, batch_seed):
        from transformers import GenerationConfig

        features = self.tokenizer.pad({"input_ids": prompts}, padding=True, return_tensors="pt").to("cuda:0")
        config = GenerationConfig(do_sample=True, temperature=TEMPERATURE, top_p=TOP_P, top_k=0,
                                  max_new_tokens=NEW_TOKENS[mode], eos_token_id=self.eos,
                                  pad_token_id=self.tokenizer.pad_token_id, use_cache=True)
        self.torch.manual_seed(batch_seed)
        with self.torch.inference_mode():
            generated = self.model.generate(**features, generation_config=config, use_model_defaults=False)
        new_tokens = generated[:, features.input_ids.size(1):].tolist()
        for tokens in new_tokens:
            end = next((i for i, token in enumerate(tokens) if token in self.eos), None)
            actual = tokens if end is None else tokens[:end + 1]
            output = self.tokenizer.decode(actual, skip_special_tokens=True)
            answer, parser = extract_answer(output, mode)
            yield answer, parser, output, actual, "length" if end is None else "eos"


def open_store(path, manifest):
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE IF NOT EXISTS manifest (json TEXT NOT NULL)")
    db.execute("""CREATE TABLE IF NOT EXISTS outputs (
        item TEXT, mode TEXT, arm TEXT, draw INTEGER, line_order INTEGER, batch_seed INTEGER,
        input_tokens INTEGER, input_sha256 TEXT, answer TEXT, parser TEXT, completion TEXT,
        token_ids TEXT, finish TEXT, PRIMARY KEY (item, mode, arm, draw))""")
    saved = db.execute("SELECT json FROM manifest").fetchone()
    if saved and saved[0] != encode(manifest):
        raise ValueError(f"Resume would change the experiment manifest in {path}")
    if not saved:
        db.execute("INSERT INTO manifest VALUES (?)", (encode(manifest),))
    db.commit()
    return db


def count_rows(db):
    return db.execute("SELECT count(*) FROM outputs").fetchone()[0]


def run_model(name, study, filesha, root, origin):
    family = name.split("/")[0]
    cohort = study["split"]
    calibration = cohort == "dev"
    tasks = study["tasks"]
    size = BATCH[family]
    path, revision = cached_model(name, origin)
    runner = Runner(path)
    outfile = root / (name.replace("/", "-") + ".sqlite")
    manifest = {"protocol": PROTOCOL, "model": name, "revision": revision, "cohort": cohort,
                "cases_sha256": filesha, "batch_size": size, "max_new_tokens": NEW_TOKENS,
                "temperature": TEMPERATURE, "top_p": TOP_P, "environment": runner.info}
    begun = time.monotonic()
    with open_store(outfile, manifest) as db:
        cached = set(db.execute("SELECT item, mode, arm, draw FROM outputs"))
        total = sum(len(rows) for _, _, _, rows in schedules(tasks, name, calibration))
        print("QUEUE", cohort, name, len(cached), "/", total, flush=True)
        next_report = 0
        for mode, draw, arm, members in schedules(tasks, name, calibration):
            for offset, cases in stable_batches(members, size):
                keys = [(task["id"], mode, arm, draw) for task in cases]
                hits = sum(key in cached for key in keys)
                if hits == len(keys):
                    continue
                if hits:
                    raise ValueError("A saved batch is incomplete; the current run commits whole batches")
                batch_seed = seed(name, cohort, mode, draw, offset)
                ids = [runner.render(task, prefix(task, arm, mode, draw)) for task in cases]
                rows = []
                for task, key, tokens, record in zip(cases, keys, ids,
                                                    runner.generate_records(ids, mode, batch_seed), strict=True):
                    answer, parser, output, token_ids, finish = record
                    rows.append((*key, order(task, draw), batch_seed, len(tokens),
                                 hashlib.sha256(encode(tokens).encode()).hexdigest(),
                                 answer, parser, output, encode(token_ids), finish))
                db.executemany("INSERT INTO outputs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
                db.commit()
                cached.update(keys)
                if len(cached) >= next_report or len(cached) == total:
                    print("PROGRESS", cohort, name, len(cached), "/", total, mode, draw, arm,
                          round(time.monotonic() - begun, 1), "s", flush=True)
                    next_report = len(cached) + 256
        if count_rows(db) != total or db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise RuntimeError(f"Output count or integrity check failed for {name}")
        parsed = db.execute("SELECT mode, count(*), count(answer) FROM outputs GROUP BY mode").fetchall()
        print("COMPLETE", cohort, name, encode(parsed), sha256(outfile), flush=True)
    db.close()
    torch = runner.torch
    del runner
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--llama-origin", type=Path, default=Path("model_origin.json"))
    parser.add_argument("--model", action="append", choices=MODELS)
    parser.add_argument("--memory-fraction", type=float)
    args = parser.parse_args()
    if args.memory_fraction is not None:
        import torch
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device=0)
    digest = sha256(args.cases)
    study = json.loads(args.cases.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    origin = json.loads(args.llama_origin.read_text(encoding="utf-8"))
    print("RUN", PROTOCOL, study["split"], digest, len(study["tasks"]), flush=True)
    for name in args.model or MODELS:
        run_model(name, study, digest, args.output, origin)
    print("RUN_COMPLETE", study["split"], flush=True)


if __name__ == "__main__":
    main()
