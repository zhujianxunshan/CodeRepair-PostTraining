# Building a training mix

[select_pairs.py](select_pairs.py) adapts the original source-balanced sampler to a flat JSONL format. Supply a pool of **already verified training pairs**. Validate provenance, holdout separation, test outcomes and token budgets upstream. The selector trusts these checks and never executes submissions.

Each row carries `task` (problem ID), `key` (one stable ID per failed program), `origin`, `target_ast` (fingerprint of the normalized target syntax tree), `split`, `verified` and the four SFT text fields. A synthetic example is shown below.

```json
{"task":"increment","key":"inc-bug-1","target_ast":"inc-fix-1","origin":"student-self","split":"train","verified":true,"problem":"Read an integer and print its successor.","code":"print(int(input()))","feedback":"Input 2. Expected 3. Got 2.","target":"print(int(input()) + 1)"}
```

Save the example to `pool.jsonl` and run the first command for a one-record check. The second command illustrates the full mix on your own larger pool.

```bash
python3 data_pipeline/select_pairs.py pool.jsonl demo.jsonl --counts 1 0 0
python3 data_pipeline/select_pairs.py full_pool.jsonl train.jsonl --counts 2048 2048 4096
```

| Source in priority order | Original count | Target |
| --- | ---: | --- |
| `student-self` | 2,048 | Model revision of its own failed answer |
| `student-repairs-submission` | 2,048 | Model revision of a historical failed submission |
| `archived` | 4,096 | Similar passing submission to the same task |

The sampler visits tasks round-robin in deterministic hash order, prioritizes the first two occurrences of a target within a source and excludes previously chosen failure keys. A shortage raises an error. The output contains only problem, code, feedback and target, ready for the [SFT command](../training/README.md).

## First-answer preferences

[select_preferences.py](select_preferences.py) pairs pre-screened Python answers generated from the problem alone. Supply one JSONL record per eligible answer. Both sides must come from your training partition. A synthetic two-record pool is shown below.

```json
{"id":"inc","problem":"Read an integer and print its successor.","code":"print(int(input()) + 1)","tokens_out":10,"status":"pass","public_ok":true,"checks":2,"split":"train","eligible":true}
{"id":"inc","problem":"Read an integer and print its successor.","code":"print(int(input()) - 1)","tokens_out":10,"status":"wrong_answer","public_ok":false,"checks":2,"split":"train","eligible":true}
```

```bash
python3 data_pipeline/select_preferences.py first_pool.jsonl pairs.jsonl --limit 1
```

For the full run use 2,048 pairs and six rounds (the defaults). Feed the resulting file to `training.preference --train`. The caller must check provenance, leakage, complete outputs, template length and verdicts upstream. Use only approved, size-bounded inputs. The selector parses syntax trees and never runs candidate programs. `checks` counts matching judgments. A pass or public failure requires two. A wrong answer observed only on the training partition's additional cases requires at least one. Remove conflicts, train/test overlaps and any negative known to pass elsewhere before selection.

Within a task, reject length ratios above 1.4. Rank by absolute log length ratio plus 0.001 times the absolute token gap, subtracting 0.16 for a negative that passes public checks. Pick at most one unused pair per task per round. Deduplicate syntax trees globally. The selector retains the first representative of each duplicate within a class. Use a stable upstream order and Python 3.9 for the original syntax tree format.
