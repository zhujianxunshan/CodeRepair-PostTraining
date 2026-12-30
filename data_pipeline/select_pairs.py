"""Compose an SFT split from previously judged, training-only repair pairs."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ORIGINS = ("student-self", "student-repairs-submission", "archived")
OUTPUT = ("problem", "code", "feedback", "target")


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def draw(pool, n, seed):
    """Round-robin across tasks. Defer the third and later uses of a target."""
    if len(pool) < n:
        raise ValueError(f"Need {n} distinct failures, only {len(pool)} available")
    by_task = defaultdict(list)
    for row in pool:
        by_task[row["task"]].append(row)
    for rows in by_task.values():
        rows.sort(key=lambda x: digest(seed + x["key"] + "|" + x["origin"]))
    tasks = sorted(by_task, key=lambda task: digest(seed + "q" + task))
    primary, deferred = [], []
    seen = Counter()
    for i in range(max(map(len, by_task.values()), default=0)):
        for task in tasks:
            if i >= len(by_task[task]):
                continue
            row = by_task[task][i]
            target = row["target_ast"]
            seen[target] += 1
            (primary if seen[target] <= 2 else deferred).append(row)
    return (primary + deferred)[:n]


def select(pool, counts, seed="draw-v2"):
    """Prioritize self-repairs when several sources share a failure key."""
    if len(counts) != 3 or min(counts) < 0 or sum(counts) == 0:
        raise ValueError("Supply three nonnegative counts with positive total")
    unique = set()
    per_key = {}
    problems = {}
    for row in pool:
        fields = ("task", "key", "target_ast", "origin") + OUTPUT
        if any(not isinstance(row.get(k), str) or not row[k].strip() for k in fields):
            raise ValueError("Expected nonempty strings for all identifiers and text")
        if row.get("split") != "train" or row.get("verified") is not True:
            raise ValueError("Only verified train examples can be selected")
        key, origin = row["key"], row["origin"]
        if origin not in ORIGINS or (key, origin) in unique:
            raise ValueError("Unrecognized origin or duplicate (key, origin)")
        unique.add((key, origin))
        if row["target"].strip() == row["code"].strip():
            raise ValueError("An unchanged submission cannot be a repair")
        if problems.setdefault(row["task"], row["problem"]) != row["problem"]:
            raise ValueError("Inconsistent problem for the same task")
        source = (row["task"], row["code"])
        if per_key.setdefault(key, source) != source:
            raise ValueError("A failure key must identify a single failed program")
    chosen, used = [], set()
    for origin, n in zip(ORIGINS, counts):
        if n:
            candidates = [
                r for r in pool if r["origin"] == origin and r["key"] not in used
            ]
            group = draw(candidates, n, seed + origin)
            chosen.extend(group)
            used.update(r["key"] for r in group)
    if len({(r["problem"], r["code"]) for r in chosen}) != len(chosen):
        raise ValueError("Assign one shared key to each distinct failing program")
    return chosen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pool", type=Path, help="Verified training pool (JSONL)")
    p.add_argument("out", type=Path, help="New SFT JSONL file")
    p.add_argument("--counts", type=int, nargs=3, default=(2048, 2048, 4096),
                   metavar=("SELF", "HISTORICAL_REPAIR", "ARCHIVED"))
    args = p.parse_args()
    with args.pool.open(encoding="utf-8") as fp:
        rows = [json.loads(line) for line in fp]
    chosen = select(rows, args.counts)
    with args.out.open("x", encoding="utf-8") as fp:
        for row in chosen:
            print(json.dumps({k: row[k] for k in OUTPUT}, ensure_ascii=False), file=fp)
    print(f"{len(chosen)} pairs across {len({r['task'] for r in chosen})} tasks")


if __name__ == "__main__":
    main()
