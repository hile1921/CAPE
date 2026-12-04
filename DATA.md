# Experiment records

[experiment_records.zip](data/experiment_records.zip) contains 45 archived files from the run directories used for the December 4 CAPE-CoT submission. [manifest.json](data/manifest.json) lists their original paths, file sizes, and SHA-256 digests. [published_values.json](data/published_values.json) contains rounded values transcribed from the final submission for verification. Legacy analysis JSON files in the archive serve as cross-checks. The replay derives its tables from the frozen inputs and saved experiment records.

| Record directory within the archive | Study inputs and observations |
| --- | --- |
| `20261127-informative-cuts/{calibration,formal}` | Single-path arithmetic panels, frozen tasks, and continuation trials |
| `20261127-answer-mode-cross/main` | Natural prefixes crossed over three source and three recipient checkpoints and scored under both response protocols |
| `20261127-checkpoint-cross/main` | Constructed and model-generated prefix trials, with punctuation and edit controls |
| `20261127-matched-cot-controls/{olmo,qwen}/main` | Main double-object arithmetic panel, with both query directions and cue conditions |
| `20261127-method-validation/am/main` | Same-template replication with unedited replays and paraphrases |
| `20261127-method-validation/attribution/main` | Fixed-target attribution records for arithmetic |
| `20261128-kbs-proofwriter/raw/formal` | Seven configurations of ProofWriter trials, aligned to the archived case manifest |
| `20261128-kbs-proofwriter/supplements` | Saved input-group attribution and Llama readout scores |

The `artifacts/` prefix in the archive preserves the run paths used by the analysis modules. Arithmetic `output` tables identify trials by `id` and store their JSON payloads in `record`. ProofWriter `outputs` tables identify trials by `(item, mode, arm, draw)`. Inputs include item IDs, solver targets, edit type and question grouping. Outputs record the completion text, final parsed answer, finish status and, where collected, the prompt token count and input hash. The separate attribution and readout records contain the paired input/output identifiers and eligibility or status fields.

A blank answer field denotes an unresolved answer. Complete pair and complete question eligibility are recorded separately. Critical and noncritical target hits use the same solver-derived target. Rates are percentages and contrasts and bounds are percentage points. Kendall's tau-b values are unitless. The replay retains question-level clustering and the study's bootstrap strata and seeds. For ProofWriter attribution, it recomputes coverage and rank statistics from the saved scores.

## Output index

| Paper location | Outputs under `reproduced/` |
| --- | --- |
| Table 1 | `table_1.csv` |
| Table 2 and Figure 8 | `table_2.csv`, `B7_four_cell_counts.csv`, `B7_pair_records.csv` |
| Figures 4–7 | `figure_4_rank_points.csv`, `figure_4_rank_changes.csv`, `answer_cue_160_tokens.csv`, `figure_7_prefix_comparison.csv` |
| Figures 9–10 | `s13_question_scores.csv`, `rank_repeatability.csv`, `s16_rank_agreement.csv` |
| S1–S4 | `B1_matching_audit.csv`, `B2_coverage_funnel.csv`, `B2_intersections.csv`, `B7_four_cell_counts.csv`, `equal_token_length.csv` |
| S5–S8 | `replay_and_paraphrase.csv`, `answer_cue_160_tokens.csv`, `llama_readout_common_pairs.csv`, `rank_repeatability.csv` |
| S9–S12 | `s9_cross_*.csv`, `s10_*_outcomes.csv`, `s11_*.csv`, `s12_attribution_gates.csv`, `attribution_question_coverage.csv` |
| S13, S14 and S16 | `s13_group_means.csv`, `s13_mean_differences.csv`, `rank_repeatability.csv`, `s14_proofwriter_continuation.csv`, `s16_rank_agreement.csv` |
| Figures S1–S3 | `s9_cross_questions.csv`, `B7_four_cell_counts.csv`, `rank_repeatability.csv` |
| Supplement 2, complete examples | `recorded_cases.json` |

Figure 1 through Figure 3 are method illustrations. Table S15 defines the notation. The listed CSVs contain numerical inputs and results for the statistical figures.

## Upstream sources and attribution

The arithmetic tasks and experiment records come from the CAPE-CoT study. The frozen logic cases adapt the open-world, depth-2/3/5 splits of ProofWriter V2020.12.3 by Oyvind Tafjord, Bhavana Dalvi, and Peter Clark. The frozen records identify the selected tasks and contain changed rules, prefixes and intervention targets. The full upstream corpus is available from its authors. [ProofWriter paper](https://aclanthology.org/2021.findings-acl.317/) · [AI2 dataset](https://aristo-data-public.s3-us-west-2.amazonaws.com/proofwriter/proofwriter-dataset-V2020.12.3.zip)

The model checkpoint revisions are in the frozen manifests and in the study scripts. Fetch the model weights from the publishers under their respective terms. [OLMo 2 1B RLVR](https://huggingface.co/allenai/OLMo-2-0425-1B-RLVR1) · [Qwen2.5-1.5B RLVR-PPO](https://huggingface.co/expx/qwen-2.5-1.5b-rlvr-ppo) · [Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)

Repository publication provides access to the code and records. The upstream sources retain their own terms.
