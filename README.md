# CodeRepair-PostTraining

**Built with Qwen** · [Mac inference](export/README.md) · [Development controls](evaluation/controls.csv)

**Can a model trained to fix broken Python programs also solve more problems on its first try?**

I tested Qwen2.5-Coder-3B-Instruct with edit-aware supervised fine-tuning (SFT), execution-reward GRPO and a final round of direct preference optimization (DPO). The last stage compares two first answers to the same problem, matched by length and judged on training tests. It uses 2,048 pairs across 501 problems.

[中文实验报告](docs/extension.md) · [Original repair study](docs/experiment.md) · [Training](training/README.md) · [Evaluation](evaluation/README.md) · [PEFT export](export/README.md)

## First answers and one retry

| Evaluation subset | Trial protocol per problem | SFT + GRPO | + First-answer DPO | Change, percentage points (95% interval) |
| --- | --- | ---: | ---: | ---: |
| 109 held-out Codeforces problems | 1 greedy + 8 sampled | 5.71% | 7.85% | +2.14 [−0.11, +4.91] |
| 254 historical AtCoder and Codeforces problems | 1 greedy + 2 sampled | 14.17% | 16.40% | +2.23 [+0.42, +4.23] |
| 96 historical APPS and TACO problems | 1 greedy + 4 sampled | 3.33% | 2.50% | −0.83 [−2.53, +0.82] |

Each trial counts separately. The table reports mean single-attempt success on custom subsets. The primary adapter was selected on 177 development problems before scoring the held-out set. Intervals pair checkpoints and resample whole contest groups. The historical gain came from AtCoder. The held-out comparison with the previous checkpoint remains uncertain.

**Same positive examples.** On 177 development problems, training on positive answers alone gave 50, 56 and 57 first passes out of 531 trials. DPO with those same positives and matched negative answers gave 77, 78 and 75 passes. The two methods used the same starting weights, order, learning rate and update count. DPO required additional computation. See the [development controls](docs/extension.md) for changes in training data and starting checkpoint.

**One more attempt.** On the 109 held-out problems, the selected adapter passed 77 of 981 first attempts. Only an observable public failure triggered a retry. Keeping the initial successes, a greedy repair reached 83 passes, a greedy rewrite using only the error report reached 88, and an independent sample reached 103. The retry strategies change the prompt or decoding rule while keeping the model fixed. Hidden failures never triggered retries.

## Earlier study on fixed failures

The original experiment asked how often each checkpoint could fix the **same** 1,072 failed submissions from 241 problems, with the failed program and feedback held fixed across repair models. Each second attempt had a 768-token limit.

| Second attempt | Base | Edit-aware SFT | SFT + GRPO |
| --- | ---: | ---: | ---: |
| Repair with the failed program and execution report | 1.67% | 6.81% | **7.61%** |
| Rewrite with the report but without the program | 11.30% | — | 13.11% |
| Rewrite with a failure flag alone | 11.80% | — | — |

Rates give equal weight to each task. Trained columns average four seeds. Dashes indicate conditions omitted from this release. These are custom subset results.

**Fixed-failure result.** With the failed program visible, post-training raised the repair rate by 5.94 percentage points. Most of that difference was already present after supervised fine-tuning. A simple prompt change also mattered. When the base model saw only the problem and a failure flag, it recovered 11.80% of failures on a task-weighted basis. The experiment supports a narrow claim about repair under fixed feedback. The best second-attempt strategy depends on what the model sees.

[中文实验报告与消融分析](docs/experiment.md) · [Training guide](training/README.md) · [Evaluation protocol](evaluation/README.md) · [Data selection](data_pipeline/README.md)

## Verify the scores

Run from the repository root with Python 3.9 or later. The commands use only the standard library, require no GPU and never execute generated programs.

```bash
python3 evaluation/recompute.py
python3 evaluation/extension.py
python3 evaluation/controls.py
python3 -m unittest evaluation.test_paired_eval -v
python3 export/test_export.py
python3 -m unittest discover -s tests -v
```

The [follow-up results](evaluation/extension.csv) contain anonymous trial-level verdicts for eight checkpoints. The extension script checks the trial structure, recomputes the rates and prints paired 95% intervals.

The [original counts](evaluation/counts.csv) preserve task-level pairing across methods. The script verifies all six reported rates, including the rewrite controls, and prints both task-weighted and submission-weighted results. For the trained repair model, 146 passes in 4,288 runs give 3.40% by submission and 7.61% by task.

## How the training works

1. [Mix verified repairs](data_pipeline/select_pairs.py). Use distinct failing programs, rotate across problems, and defer heavily repeated targets. The main run used 4,096 historical pairs, 2,048 model repairs of historical submissions and 2,048 self-repairs.
2. [Learn where to edit](training/supervised.py). Align the old and target token sequences, weight edited positions 4×, and penalize copying the old token at the first divergence. Train rank-16 adapters on the query and value projections.
3. [Optimize with execution feedback](training/grpo.py). Sample six solutions per state. Use a binary reward from a separate judge, skip groups with identical rewards, then take two clipped policy updates with fixed advantages.
4. [Compare first answers](training/preference.py). Start from the repair adapter and keep a frozen reference. [Match passing and failing answers](data_pipeline/select_preferences.py) for each problem and optimize their relative log likelihood. [Positive-only SFT](training/chosen.py) checks whether the same passing examples suffice on their own.

The [training CLI](training/train.py) is a portable adaptation of the experiment code. It reads local examples, model files and a user-provided judge client. See the [training guide](training/README.md) for input schemas, ablations and CPU tests. Independent runs and evaluation shards used a pool of two eight-GPU A100 hosts. One training process used one GPU.

## Release scope

This repository contains the core training implementation, two pair selectors, adapter export code, aggregate measurements and anonymized evaluation counts. The counts support score verification without rerunning inference. Repeating training requires authorized data, a local model and an isolated evaluation service. This release omits problem statements, third-party solutions, test inputs, model weights, generated submissions and infrastructure logs.

See [sources and usage](docs/sources.md) for the model and dataset terms.
