"""Recalculate one-shot repair rates from anonymous, paired task counts."""

import csv
from collections import Counter
from fractions import Fraction
from pathlib import Path

SEEDS = (17, 43, 71, 101)
GROUPS = {
    "Base": ("base",),
    "SFT": tuple(f"sft_{s}" for s in SEEDS),
    "SFT + GRPO": tuple(f"grpo_{s}" for s in SEEDS),
    "Base rewrite, flag": ("rewrite_flag",),
    "Base rewrite, report": ("rewrite_detail",),
    "SFT + GRPO rewrite, report": tuple(f"grpo_rewrite_detail_{s}" for s in SEEDS),
}
# Independent checks against the original score table (total successes, macro %).
REFERENCE = {
    "Base": (7, "1.67%"),
    "SFT": (130, "6.81%"),
    "SFT + GRPO": (146, "7.61%"),
    "Base rewrite, flag": (60, "11.80%"),
    "Base rewrite, report": (58, "11.30%"),
    "SFT + GRPO rewrite, report": (289, "13.11%"),
}


def load_counts(path):
    """Read one row per task. Identical rows can represent distinct tasks."""
    sources = Counter()
    counts = []
    fields = ["failures"] + [col for group in GROUPS.values() for col in group]
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["source", *fields]:
            raise ValueError("Unexpected column names or order")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Wrong number of columns on line {reader.line_num}")
            values = {field: int(row[field]) for field in fields}
            n = values["failures"]
            if not 1 <= n <= 5 or not all(0 <= v <= n for v in values.values()):
                raise ValueError(f"Invalid counts on line {reader.line_num}")
            sources[row["source"]] += n
            counts.append(values)
    if len(counts) != 241 or sources != {"AtCoder": 607, "Codeforces": 465}:
        raise ValueError("Unexpected task count or failure count by source")
    return counts


def score(counts, columns):
    """Give each task equal weight in macro and each failed program in micro."""
    successes = 0
    attempts = 0
    task_rates = []
    for row in counts:
        hits = sum(row[col] for col in columns)
        trials = row["failures"] * len(columns)
        task_rates.append(Fraction(hits, trials))
        successes += hits
        attempts += trials
    macro = sum(task_rates) / len(task_rates)
    return successes, attempts, macro, Fraction(successes, attempts)


def main():
    counts = load_counts(Path(__file__).with_name("counts.csv"))
    print(f"{len(counts)} tasks, {sum(r['failures'] for r in counts)} common failures")
    print(f"{'Condition':<30} {'Passed/runs':>12} {'Macro':>9} {'Micro':>9}")
    for label, columns in GROUPS.items():
        hits, total, macro, micro = score(counts, columns)
        pct = f"{float(macro):.2%}"
        if (hits, pct) != REFERENCE[label]:
            raise ValueError(f"Mismatch with archived results for {label}")
        print(f"{label:<30} {hits:>6}/{total:<5} {pct:>9} {float(micro):>9.2%}")


if __name__ == "__main__":
    main()
