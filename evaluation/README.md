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
