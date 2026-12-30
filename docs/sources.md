# Materials and scope

This project was conducted for non-commercial research and evaluation. Obtain each external asset under its own terms. No base model, adapter, benchmark corpus or judge dataset is distributed here.

- **Model** — [Qwen2.5-Coder-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct) by the Qwen team. Review the [model license](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct/blob/main/LICENSE) before use.
- **Training** — [CodeContests](https://huggingface.co/datasets/deepmind/code_contests) by DeepMind. See the [original repository](https://github.com/google-deepmind/code_contests#license) for attribution, Codeforces, Description2Code, Project CodeNet and third-party material terms.
- **Evaluation** — AtCoder tasks from [LiveCodeBench Lite](https://huggingface.co/datasets/livecodebench/code_generation_lite) and Codeforces tasks from [Open-R1](https://huggingface.co/datasets/open-r1/codeforces). Only anonymized pass counts from the local experiments are included. The separate 109-problem Codeforces split includes 9 CodeContests test problems, 13 Open-R1 problems, 55 APPS problems and 32 TACO problems. The older, 96-problem first-attempt check also used [APPS](https://github.com/hendrycks/apps) and [TACO](https://huggingface.co/datasets/BAAI/TACO).
- **Methods** — [LoRA](https://arxiv.org/abs/2106.09685), [unlikelihood training](https://arxiv.org/abs/1908.04319) and [GRPO in DeepSeekMath](https://arxiv.org/abs/2402.03300).

The repository is a source release of the study's core algorithms and measured results. Dataset and model licenses do not grant rights to unrelated code or material in this repository.

## Follow-up methods

- [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) motivates the pairwise objective with a frozen reference.
- [OpenCodeInterpreter](https://arxiv.org/abs/2402.14658) compares single-turn and feedback data mixtures. Here the two tasks use separate token normalizations.
- [SCoRe](https://arxiv.org/abs/2409.12917) studies first attempts and self-correction jointly. This project exposes public execution failures during retries.
- [RLEF](https://arxiv.org/abs/2410.02089) motivates separating feedback the model sees from additional tests used to score it.
- [Is Self-Repair a Silver Bullet for Code Generation?](https://arxiv.org/abs/2306.09896) motivates independent resampling as a second-attempt control.

These papers informed the controls and hypotheses. All percentages in the follow-up report come from this project's experiments.
