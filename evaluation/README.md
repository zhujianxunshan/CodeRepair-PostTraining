# One-shot repair evaluation

Run `python3 evaluation/recompute.py` from the project root with Python 3.9 or later. The script uses only the standard library and needs no model, network access or GPU. It recalculates scores from per-task counts, checks the totals and macro averages against the experiment log, and exits with an error on a mismatch.

## Evaluation protocol

The base model produced one greedy and four sampled answers for each of 155 AtCoder and 99 Codeforces problems. Of the 1,270 first answers, 166 passed all available checks. Another 32 passed the public checks but failed the held-out tests. Only the remaining 1,072 answers triggered a second attempt, spanning 241 tasks. Every condition used these same failures with at most 768 new tokens per attempt. Success required passing the public and held-out checks.

| Column in [counts.csv](counts.csv) | Model | Information supplied in addition to the problem | Macro | Micro |
| --- | --- | --- | ---: | ---: |
| `base` | Base | Failed program and execution report | 1.67% | 0.65% |
| `sft_*` | SFT | Failed program and execution report | 6.81% | 3.03% |
| `grpo_*` (seed only) | SFT + GRPO | Failed program and execution report | 7.61% | 3.40% |
| `rewrite_flag` | Base | Failure flag only | 11.80% | 5.60% |
| `rewrite_detail` | Base | Execution report only | 11.30% | 5.41% |
| `grpo_rewrite_detail_*` | SFT + GRPO | Execution report only | 13.11% | 6.74% |

## How to read the counts

Each row represents a distinct task. The `failures` column counts its original failed programs. Other numeric columns count successful second attempts for each condition. The suffixes 17, 43, 71 and 101 identify training seeds. The base model has one run. Rows are sorted by their counts within each source, so identical rows should be retained. The file omits task identifiers, problem statements, code and test cases.

**Macro** averages the success fraction for each task with equal weight across tasks and training seeds. **Micro** divides total successes by total repair attempts. A model that repairs one of one failures on one task and one of five on another has a 60% macro rate and a 33.33% micro rate. For SFT + GRPO, 146 successes across 4,288 attempts give 3.40% micro and 7.61% macro.

**Scope.** The first three rows measure repair with the same supplied program and feedback. Removing the failed program changes the prompt and can improve the base model's score. The 0.80 percentage point gain from adding GRPO remains uncertain. The counts support arithmetic verification of the reported rates. They do not reproduce per-submission test runs, estimate uncertainty across competitions, or establish improved first-attempt problem solving.

## First-answer and retry study

Run `python3 evaluation/extension.py` to check the follow-up data and recompute the tables. The results CSV uses synthetic question and contest identifiers local to each split. Read bit strings as text so leading zeroes are preserved.

| Split | Questions | Clusters | Trials per model and question |
| --- | ---: | ---: | ---: |
| ab, historical AtCoder and Codeforces | 254 | 72 | 3 |
| solo, historical APPS and TACO | 96 | 90 | 5 |
| new, independent Codeforces subset | 109 | 85 | 9 |

Each row of [extension.csv](extension.csv) represents one question and one checkpoint. The first bit is greedy. Remaining bits use temperature 0.75 in successive trials. Each column uses the same trial order.

- `first` gives the full-test verdict on each initial program. `retry` indicates an observable public failure. A hidden-only failure stays a failure in every column.
- `repair`, `rewrite` and `again` give final outcomes including retained first passes. The first two use greedy decoding with execution feedback, with and without the original program. The last uses an independent draw from the original question. Empty cells identify unmeasured conditions.
- `fixed_pass` and `fixed_n` count successes and attempts on the original shared failure states. The mean excludes tasks with zero such states. This rerun uses one checkpoint per row. The original four-seed averages in counts.csv refer to an earlier run.
- `dpo17`, `dpo43` and `dpo71` start from the same seed-17 GRPO adapter and vary only the DPO shuffle seed. `lr6_17` and `lr6_43` use 6e-5 instead of 4e-5. Primary comparisons use dpo43, selected on development data.
- Each split is analyzed separately. The comparison uses 10,000 paired cluster bootstrap samples, seed 43, with equal weights by question. Cluster identity spans source datasets within a split. Confidence intervals condition on the fitted checkpoints and draws.

For other data, [paired_eval.py](paired_eval.py) accepts paired JSONL files with id, source, contest, trial, first, and final fields. Its cluster key is (source, contest). Set source to the common contest platform when the same competition appears in different collections.

The historical split labels LiveCodeBench Lite AtCoder as `lite` and Open-R1 Codeforces as `fresh`. For the 109-problem split, the platform is Codeforces throughout. The `origin` column identifies the collection. Greedy first attempts are trial zero. Sampled trials use PyTorch seeds 71251 + trial number and independent retries use 95171 + trial number. Each batch shares an RNG stream. The same prompt, seed and checkpoint can give different outputs if batched differently. Maximum length is 768 new tokens, with top-p 1 and no top-k filter for sampled decoding. Truncated generations fail. Only eligible public failures contribute a second answer.

## Supplemental controls

Run `python3 evaluation/controls.py` for counts on [controls.csv](controls.csv). The first three development trials are a prefix of the nine-trial runs. Do not add these counts together. Model selection used the development set. This table only includes the controls discussed in the follow-up study. All data identifiers are synthetic.

| Model label | Setting |
| --- | --- |
| base, sft, grpo, dpo17/43/71, lr6_17/43 | Same checkpoints as extension.csv |
| lr8_17 | DPO at 8e-5, shuffle seed 17 |
| direct50, directpro | Equal parts verified first answers and repairs, starting from the base and GRPO respectively |
| mixself | Equal parts model-generated first answers and repairs, starting from GRPO |
| dual17/29 | Extra GRPO with 6 first-answer prompts and 2 repair prompts per step, 6 candidates each, 48 steps, 1e-5 learning rate |
| positive17/43/71 | Positive-only cross-entropy on the chosen side of the preference data, matching each shuffle seed |
| grpo_parentN, dpo43_parentN | Original repair seed N before and after DPO using shuffle seed 43 |
| n512_S, n1024_S | First 512 pairs repeated four times or first 1,024 repeated twice, shuffled once with seed S |
| extra17/43 | A further DPO stage from dpo43 using 2,048 new pairs, learning rate 2e-5 |

The `solo` controls are **16 extra sampled trials** (indices 5–20 at temperature 0.75), with the same task IDs as the five original trials in extension.csv. No greedy trial appears in the supplemental rows. This sensitivity analysis was added after viewing the original results.
