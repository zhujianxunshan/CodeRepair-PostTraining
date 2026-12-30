"""Build same-problem preference pairs from pre-screened training answers."""
import argparse
import ast
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def choose(rows, limit=2048, rounds=6):
    """Apply length matching, round-robin coverage and global AST deduplication."""
    if min(limit, rounds) < 1:
        raise ValueError("Expected positive limit and round count")
    groups, problems, positive = {}, {}, set()
    for row in rows:
        task = row["id"]
        if any(not isinstance(row[k], str) or not row[k].strip()
               for k in ("id", "problem", "code")):
            raise ValueError("Missing id, problem or code")
        if row["split"] != "train" or row["eligible"] is not True:
            raise ValueError("Only supply eligible training examples")
        if problems.setdefault(task, row["problem"]) != row["problem"]:
            raise ValueError("Inconsistent problem text")
        if type(row["tokens_out"]) is not int or not 1 <= row["tokens_out"] <= 768:
            raise ValueError("Invalid token count")
        success = row["status"] == "pass"
        if row["status"] not in ("pass", "wrong_answer") or type(row["public_ok"]) is not bool:
            raise ValueError("Expected pass or wrong_answer and boolean public_ok")
        if success and not row["public_ok"]:
            raise ValueError("Success requires passing public checks")
        minimum = 2 if success or not row["public_ok"] else 1
        if type(row["checks"]) is not int or row["checks"] < minimum:
            raise ValueError("Insufficient consistent judgments")
        key = digest(ast.dump(ast.parse(row["code"])))
        if success:
            positive.add(key)
        group = groups.setdefault(task, ({}, {}))
        group[int(success)].setdefault(key, row)

    edges = defaultdict(list)
    for task, (neg, pos) in groups.items():
        for a, x in pos.items():
            for b, y in neg.items():
                n, m = x["tokens_out"], y["tokens_out"]
                gap = abs(math.log(n / m))
                if b in positive or gap > math.log(1.4):
                    continue
                cost = gap + .001 * abs(n - m) - .16 * y["public_ok"]
                edges[task].append((cost, digest(x["code"]), digest(y["code"]), a, b))
        edges[task].sort()

    selected, used = [], set()
    for turn in range(rounds):
        for task in sorted(edges, key=lambda t: digest(f"pair1 {turn} {t}")):
            for _, _, _, a, b in edges[task]:
                if a in used or b in used:
                    continue
                neg, pos = groups[task]
                selected.append(dict(id=task, problem=problems[task],
                                     target=pos[a]["code"], rejected=neg[b]["code"]))
                used.update((a, b))
                if len(selected) == limit:
                    return selected
                break
    raise ValueError(f"Only {len(selected)} eligible pairs for requested {limit}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pool", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--limit", type=int, default=2048)
    p.add_argument("--rounds", type=int, default=6)
    args = p.parse_args()
    with args.pool.open(encoding="utf-8") as src:
        pairs = choose(map(json.loads, src), args.limit, args.rounds)
    with args.output.open("x", encoding="utf-8") as dest:
        for pair in pairs:
            print(json.dumps(pair, ensure_ascii=False), file=dest)
