# CodeRepair-PostTraining

**When a Python program fails, should a language model repair it or start over?**

This study compares the two strategies on the same 1,072 failed submissions from 241 programming tasks. Each model gets one more attempt, capped at 768 generated tokens. All experiments use Qwen2.5-Coder-3B-Instruct or LoRA adapters on that base.

| Second attempt | Base | Edit-aware SFT | SFT + GRPO |
| --- | ---: | ---: | ---: |
| Repair with the failed program and execution report | 1.67% | 6.81% | **7.61%** |
| Rewrite with the report but without the program | 11.30% | — | 13.11% |
| Rewrite with a failure flag alone | 11.80% | — | — |

Rates give equal weight to each task. Trained columns average four seeds. Dashes indicate conditions omitted from this release. These are custom subset results.

**The main finding.** With the failed program visible, post-training raised the repair rate by 5.94 percentage points. Most of that difference was already present after supervised fine-tuning. A simple prompt change also mattered. When the base model saw only the problem and a failure flag, it recovered 11.80% of failures on a task-weighted basis. The experiment supports a narrow claim about repair under fixed feedback. The best second-attempt strategy depends on what the model sees.

[中文实验报告与消融分析](docs/experiment.md) · [Training guide](training/README.md) · [Evaluation protocol](evaluation/README.md) · [Data selection](data_pipeline/README.md)

## Verify the scores

Run from the repository root with Python 3.9 or later. The commands use only the standard library, require no GPU and never execute generated programs.

```bash
python3 evaluation/recompute.py
python3 -m unittest discover -s tests -v
```

The [anonymous counts](evaluation/counts.csv) preserve task-level pairing across methods. The script verifies all six reported rates, including the rewrite controls, and prints both task-weighted and submission-weighted results. For the trained repair model, 146 passes in 4,288 runs give 3.40% by submission and 7.61% by task.

## How the training works

1. [Mix verified repairs](data_pipeline/select_pairs.py). Use distinct failing programs, rotate across problems, and defer heavily repeated targets. The main run used 4,096 historical pairs, 2,048 model repairs of historical submissions and 2,048 self-repairs.
2. [Learn where to edit](training/supervised.py). Align the old and target token sequences, weight edited positions 4×, and penalize copying the old token at the first divergence. Train rank-16 adapters on the query and value projections.
3. [Optimize with execution feedback](training/grpo.py). Sample six solutions per state. Use a binary reward from a separate judge, skip groups with identical rewards, then take two clipped policy updates with fixed advantages.

The [training CLI](training/train.py) is a portable adaptation of the experiment code. It reads local examples, model files and a user-provided judge client. See the [training guide](training/README.md) for input schemas, ablations and CPU tests. Independent runs and evaluation shards used a pool of two eight-GPU A100 hosts. One training process used one GPU.

## Release scope

This repository contains the core training implementation, training-pair selector, original aggregate measurements and anonymized evaluation counts. The counts support score verification without rerunning inference. Repeating training requires authorized data, a local model and an isolated evaluation service. This release omits problem statements, third-party solutions, test inputs, model weights, generated submissions and infrastructure logs.

See [sources and usage](docs/sources.md) for the model and dataset terms.
