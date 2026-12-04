# CAPE-CoT

Code and experiment records accompanying *CAPE-CoT: A Paired-Edit Test of Chain-of-Thought Faithfulness across Training Checkpoints* by Fuhong Cai, Lichao Wang, Yifan Wang, and Jingjing Zhou. The release corresponds to the 4 December 2026 *Knowledge-Based Systems* submission.

```sh
git clone --branch v2026.12.04 https://github.com/hile1921/CAPE-CoT-reproducibility.git
cd CAPE-CoT-reproducibility
```

## Run CAPE-CoT on a new question

Edit [the example question](examples/new_question.json) to supply two independent sites, the queried site, and a signed change to one subtotal. The entry point supports the eight double-object arithmetic templates used in the study. It constructs the unedited, critical, and matched noncritical prefixes. The solver computes the reference answer and the target implied by the critical edit. Both edited answers are scored against that same target.

To generate continuations, use a BF16-capable CUDA GPU and a CUDA-enabled PyTorch installation. The example uses the exact archived Qwen step 1700 revision, greedy decoding, and a budget of 160 new tokens. It checks the model weights, tokenizer checksum, and equal prompt lengths. The first run downloads about 3 GB of model weights.

```sh
python -m pip install -r requirements-inference.txt
python cape_cot.py examples/new_question.json --model qwen-1700 --out new_result.json
```

Use `--snapshot PATH` to use a local checkpoint. Run `python cape_cot.py --help` for the other pinned checkpoints. To use continuations from another model, run the script with only the question to obtain the prompt and prefixes. Then pass a JSON file with text for `critical` and `noncritical`. Include `unedited` to retain the baseline answer. Each continuation should end with a line such as `Final answer: 174`.

The following command uses hand-written example responses and exercises construction, parsing, and scoring with the Python standard library. It returns reference answer 180, target 174, and paired score 1. The paired score is undefined if either edited answer cannot be parsed.

```sh
python cape_cot.py examples/new_question.json --responses examples/illustrative_completions.json
```

| Template | Final operation on the grouped subtotal `s = a × b` |
| --- | --- |
| `books`, `tools` | `(s + c) × d` |
| `plants`, `tiles` | `(s − c) × d` |
| `parcels`, `coins` | `s + c − d` |
| `trips`, `scans` | `s × d + c` |

## Recompute the paper results

Use Python 3.13 with the replay dependencies below. The versioned archive includes the frozen tasks, trial outputs, and saved attribution and readout records. The replay runs on CPU with no model downloads. It verifies the archive and file hashes, opens the saved SQLite databases read-only, and writes new CSVs for the paper's analyses.

```sh
python -m pip install -r requirements.txt
python reproduce.py --out reproduced
```

Open `reproduced/table_2.csv` for the main paired effects and `reproduced/verification.json` for comparisons against the KBS submission. [DATA.md](DATA.md) maps the output files to the main text and supplement and describes the record schema and third-party sources.

## Cite the record

Cai, F., Wang, L., Wang, Y., and Zhou, J. (2026). *CAPE-CoT experiment records and reproduction code*, version v2026.12.04. GitHub. [Versioned release](https://github.com/hile1921/CAPE-CoT-reproducibility/releases/tag/v2026.12.04)
