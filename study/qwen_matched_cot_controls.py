"""Prepare and run the matched CoT controls on the pinned Qwen RLVR trajectory."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
from pathlib import Path
import shutil

import matched_cot_controls as experiment


REPO = "expx/qwen-2.5-1.5b-rlvr-ppo"
PINS = {"step-100": "38943725f690503841087385d708ca2680e730e2",
        "step-900": "5ae9816b801355c21bde0efe7502b10b69ca9973",
        "step-1700": "c26b857e160766f096e6a664a5e443485bbb01fc"}
WEIGHTS = {"step-100": "9c87a25974f788480911a65b261a39d98b13c25b9f30403779a7606fd1f0b3cf",
           "step-900": "387e95795d7894a74750fd712edc28c23f13218ee38b7509c05b330274bdc38a",
           "step-1700": "cecee35afa5322fc92aa472dd7b69f96dbe4b7abecd8acd3dfd9dc6773682719"}
TOKENIZER = "9c5ae00e602b8860cbd784ba82a8aa14e8feecec692e7076590d014d7b7fdafa"
SIZE = 3_087_467_144


class FixedDecodingRunner(experiment.ModeRunner):
    def __init__(self, path):
        from transformers import GenerationConfig

        super().__init__(path)
        requested = GenerationConfig(do_sample=False, max_new_tokens=160, eos_token_id=self.eos)
        effective, _ = self.model._prepare_generation_config(requested, use_model_defaults=False)
        if effective.do_sample or effective.repetition_penalty != 1.0:
            raise ValueError("Checkpoint defaults leaked into the requested greedy protocol")
        self.model.generate = partial(self.model.generate, use_model_defaults=False)
        print("QWEN_GREEDY_DECODE_VERIFIED", path.name, flush=True)


def file_sha(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def model_path(snapshots, stage):
    path = snapshots / PINS[stage]
    weight = path / "model.safetensors"
    if weight.stat().st_size != SIZE or file_sha(weight) != WEIGHTS[stage]:
        raise ValueError(f"Weight mismatch at {stage}")
    if file_sha(path / "tokenizer.json") != TOKENIZER:
        raise ValueError(f"Tokenizer mismatch at {stage}")
    print("QWEN_MODEL_VERIFIED", stage, str(path), flush=True)
    return path


def download(snapshots, stage, use_ranges):
    from huggingface_hub import snapshot_download

    revision = PINS[stage]
    print("QWEN_DOWNLOAD_STARTED", stage, revision, flush=True)
    destination = snapshots / revision
    patterns = ["*.json", "merges.txt"]
    if not use_ranges:
        patterns.append("model.safetensors")
    snapshot_download(REPO, revision=revision, local_dir=snapshots / revision, max_workers=4,
                      allow_patterns=patterns)
    if use_ranges and not (destination / "model.safetensors").is_file():
        download_ranges(destination, revision, stage)
    model_path(snapshots, stage)


def download_ranges(destination, revision, stage):
    from concurrent.futures import as_completed
    from stage_checkpoint_ranges import fetch

    block = 32 * 1024 * 1024
    url = f"https://huggingface.co/{REPO}/resolve/{revision}/model.safetensors"
    chunks = destination / ".range-parts"
    chunks.mkdir(exist_ok=True)
    paths = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = [pool.submit(fetch, url, start, min(start + block, SIZE) - 1, chunks, SIZE)
                for start in range(0, SIZE, block)]
        for job in as_completed(jobs):
            offset, path = job.result()
            paths[offset] = path
            if len(paths) in (1, len(jobs)) or len(paths) % 10 == 0:
                print("QWEN_RANGE_PROGRESS", stage, len(paths), "/", len(jobs), flush=True)
    temporary = destination / "model.safetensors.range-assembled"
    with temporary.open("wb") as assembled:
        for offset in sorted(paths):
            with paths[offset].open("rb") as source:
                shutil.copyfileobj(source, assembled, 8 * 1024 * 1024)
    if temporary.stat().st_size != SIZE or file_sha(temporary) != WEIGHTS[stage]:
        raise ValueError(f"Assembled checkpoint differs from the expected digest at {stage}")
    temporary.replace(destination / "model.safetensors")
    for path in paths.values():
        path.unlink()


def run(args):
    # Run the same panel and analysis with the independent model lineage.
    experiment.PINS = PINS
    experiment.WEIGHTS = WEIGHTS
    experiment.EARLY, _, experiment.LATE = PINS
    experiment.model_path = model_path
    experiment.ModeRunner = FixedDecodingRunner
    calibration, main = experiment.panel(args.per_form)
    experiment.run(calibration, "calibration", args)
    experiment.run(main, "main", args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "stage-ranges", "run"))
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--stage", choices=PINS)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--per-form", type=int, default=32)
    args = parser.parse_args()
    if args.action in ("stage", "stage-ranges"):
        stages = (args.stage,) if args.stage else PINS
        with ThreadPoolExecutor(max_workers=len(stages)) as pool:
            list(pool.map(lambda stage: download(args.snapshots, stage, args.action == "stage-ranges"), stages))
        print("QWEN_WEIGHTS_READY", flush=True)
    else:
        if args.work is None:
            parser.error("--work is required for inference")
        run(args)
