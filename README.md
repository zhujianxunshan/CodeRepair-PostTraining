# Post-training Qwen2.5-Coder-3B for Python problem solving and repair

[中文完整实验报告](docs/extension.md) · [Repair experiments](docs/experiment.md) · [Training](training/README.md) · [Evaluation](evaluation/README.md) · [Mac inference and PEFT export](export/README.md)

I started with **Qwen2.5-Coder-3B-Instruct** and a practical problem. When a Python program failed a public example, the model often returned the same broken program. Training on repairs helped it make useful edits, but first attempts on two other problem sets got worse. I then tested how to teach the model to solve a problem from scratch while keeping its repair skills.

The selected model reused first attempts from the original data collection. For each problem, I paired a passing program with a similar-length program that ran but gave a wrong answer. Training on these comparisons improved both first attempts and fixed-input repair on the historical contest set. The gains varied across problem sets.

## 1. Start with the failed program

The base model copied the failed program unchanged in **87.41%** of the original repair attempts. Correct and incorrect programs often share most of their tokens, so a model can get many tokens right while repeating the bug.

- **Build the data.** I collected 37,660 first answers and 69,702 repair attempts on 1,816 CodeContests training problems. The [repair training set](data_pipeline/README.md) contained 4,096 pairs of historical submissions, 2,048 model repairs of historical submissions and 2,048 self-repairs.
- **Focus supervision on edits.** [LoRA supervised fine-tuning](training/supervised.py) weighted changed tokens 4× and penalized copying the old token at the first difference. On development problems, repair improved from 1.77% with ordinary cross-entropy to 3.67% with weighting and 4.95% with both changes.
- **Use execution feedback.** [GRPO](training/grpo.py) sampled six programs per repair prompt and used a binary reward from an isolated judge. Groups with identical rewards supplied no learning signal and were skipped.

In the [original evaluation](docs/experiment.md), every model received the same 1,072 failed programs and public reports from 241 problems. The task-averaged repair rate rose from **1.67%** for the base model to **6.81%** after SFT and **7.61%** after GRPO. The trained scores average four seeds. Unchanged copies fell to 19.89% after SFT and 15.93% after GRPO. Most of the gain came from SFT. The additional 0.80 percentage points from GRPO had a 95% interval of [−0.05, +1.81].

## 2. Check what happens without a failed program

Every training input in the main repair run included code and feedback. A first attempt starts with the problem alone. I tested that difference by giving each model one greedy and four sampled attempts per problem, scoring each attempt separately.

| Early first-attempt check | Problems | Base | Repair SFT + GRPO, four-seed mean |
| --- | ---: | ---: | ---: |
| Development | 177 | 9.60% | 11.98% |
| APPS | 47 | 5.96% | 4.36% |
| TACO | 49 | 1.63% | 0.92% |

The development score improved while both external subsets slipped. The declines were small and uncertain. They were enough to change how I selected models. I began tracking first attempts, success after one optional repair, and repair of a shared set of failures separately.

## 3. Compare ways to train both skills

Teacher distillation exposed a trade-off. I used 2,912 teacher programs as targets for both first attempts and repairs. Continuing from the repair checkpoint raised fixed-failure repair from 5.20% to 6.35% on 169 development problems. First-attempt success on all 177 development problems fell from 11.98% to 6.95%. Both comparisons average four training seeds.

For the next comparison I evaluated one repair checkpoint alongside the new candidates. Each count covers 531 trials on 177 development problems. The last column includes first-attempt successes. Only a public failure allowed one repair.

| Training choice | First passes | Passes after up to one repair |
| --- | ---: | ---: |
| Repair SFT + GRPO | 69 | 81 |
| [50/50 SFT](training/joint.py) from base, solutions from 1,773 problems | 47 | 59 |
| 50/50 SFT from repair, model answers from 537 problems | 53 | 72 |
| [Reward both tasks with GRPO](training/dual.py), two seeds | 65, 71 | 79, 84 |
| [Train on passing first answers alone](training/chosen.py), three seeds | 50, 56, 57 | 62, 71, 70 |
| [Compare passing and failing first answers with DPO](training/preference.py), same three seeds | **77, 78, 75** | **91, 103, 92** |

The last two rows use shuffle seeds 17, 43 and 71 in that order. I held the starting weights, positive programs, shuffle order, learning rate and 128 updates fixed. Direct preference optimization (DPO) also used the wrong answers and a frozen copy of the repair model. It took more computation, but outperformed positive-only training for all three seeds.

The [pair selector](data_pipeline/select_preferences.py) produced **2,048 pairs from 501 training problems**. The median length gap was two tokens. Of the wrong answers, 196 passed the public examples and failed additional training tests. I selected `dpo43` using nine development trials per problem, giving equal weight to first-attempt and final success, before scoring the independent holdout.

## 4. Re-evaluate the full training sequence

The table uses **one checkpoint per stage in the same evaluation run**. The first two columns cover 254 historical AtCoder and Codeforces problems with three trials each. The final column replays the original 1,072 failures and averages repair rates equally over 241 problems. The earlier four-seed scores belong to a separate run.

| Checkpoint | First attempt | After up to one repair | Repair of fixed failures |
| --- | ---: | ---: | ---: |
| Qwen2.5-Coder-3B-Instruct | 13.91% | 14.30% | 2.50% |
| + Edit-aware SFT | 14.44% | 16.27% | 6.85% |
| + Execution-reward GRPO | 14.17% | 16.54% | 7.07% |
| + First-answer DPO | **16.40%** | **18.24%** | **9.43%** |

DPO added 17 first passes in 762 trials (+2.23 percentage points, paired 95% interval [+0.42, +4.23]). AtCoder gained 19 and Codeforces lost two. On the identical failed programs, repair improved on 19 problems, stayed level on 218 and declined on four. On each model's own mistakes, the number of extra passes from repair fell from 18 to 14. A better first attempt changes which failures remain.

## 5. Test generalization and retry strategies

On **109 held-out Codeforces problems**, first-attempt success increased from 56/981 (5.71%) to 77/981 (7.85%). Success after one optional repair went from 65/981 (6.63%) to 83/981 (8.46%). Both paired 95% intervals for the changes include zero. Of the 21 additional first passes, 19 came from 12 problems both models already solved at least once.

On the **96 historical APPS and TACO problems**, the repair checkpoint beat the selected DPO checkpoint on first attempts, 3.33% to 2.50%. Sixteen extra random draws per problem gave 3.65% and 3.32%. The selected model still struggled on the subsets that prompted the change in training.

With the DPO weights and first attempts held fixed on the 109 problems, retrying the 817 public failures produced 83 total passes with greedy repair, 88 with a report-only rewrite and 103 with independent sampling. These differences measure inference choices. They also make independent resampling a useful baseline for future repair training.

## Verify the results

Run from the repository root with Python 3.9 or later. These commands use the standard library and never execute generated programs.

```bash
python3 evaluation/recompute.py
python3 evaluation/extension.py
python3 evaluation/controls.py
python3 -m unittest evaluation.test_paired_eval -v
python3 export/test_export.py
python3 -m unittest discover -s tests -v
```

[Original counts](evaluation/counts.csv) cover fixed failures and rewrite baselines. [Trial verdicts](evaluation/extension.csv) cover the unified evaluation and [supplementary controls](evaluation/controls.csv) cover development comparisons and extra samples. The [Chinese report](docs/extension.md) also records early diagnostics and distillation summaries that are outside these three files.

The [training guide](training/README.md) describes local data, model and judge requirements. Each training process used one GPU. Independent runs and evaluation shards shared two eight-GPU A100 hosts. The repository includes source code and anonymized measurements. It omits problem statements, solutions, test inputs, model weights and infrastructure logs. See [sources and usage](docs/sources.md) for individual terms.
