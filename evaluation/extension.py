"""Check and summarize the follow-up runs. Requires only the Python standard library."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

if __package__:
    from .paired_eval import bootstrap
else:
    from paired_eval import bootstrap


SIZES = {"ab": (254, 72, 3), "solo": (96, 90, 5), "new": (109, 85, 9)}
MODELS = ("base", "sft", "grpo", "dpo17", "dpo43", "dpo71", "lr6_17", "lr6_43")
MODES = ("first", "repair", "rewrite", "again")


ORIGINS = {
    "ab": {"lite": 155, "fresh": 99}, "solo": {"apps": 47, "taco": 49},
    "new": {"apps": 55, "taco": 32, "open-r1": 13, "cc-test": 9}
}
COLUMNS = "split origin task contest model first retry repair rewrite again fixed_pass fixed_n".split()


def read_scores(path, split):
    if not __debug__:
        raise RuntimeError("Run without -O so validation is enabled")
    tasks, contests, trials = SIZES[split]
    with open(path, newline="", encoding="utf-8") as src:
        reader = csv.DictReader(src)
        if reader.fieldnames != COLUMNS:
            raise ValueError("Unexpected columns")
        rows = []
        for r in reader:
            if r["split"] not in SIZES or None in r or None in r.values():
                raise ValueError(f"Invalid row {reader.line_num}")
            if r["split"] == split:
                rows.append(r)
    scores = {m: {} for m in MODELS}
    metadata = {}
    for r in rows:
        m, q = r["model"], r["task"]
        assert q and r["contest"] and m in scores and q not in scores[m]
        meta = (r["origin"], r["contest"], r["fixed_n"])
        assert metadata.setdefault(q, meta) == meta
        fields = ["first"]
        if split != "solo":
            fields += ["repair", "retry"]
        if split == "new" and m in ("base", "grpo", "dpo43"):
            fields += ["rewrite", "again"]
        for label in MODES + ("retry",):
            if label in fields:
                assert len(r[label]) == trials and set(r[label]) <= {"0", "1"}
            else:
                assert not r[label]
        for i, bit in enumerate(r["first"]):
            if split == "solo":
                continue
            if r["retry"][i] == "1":
                assert bit == "0"
            else:
                assert all(r[label][i] == bit for label in fields if label != "retry")
        if split == "ab":
            assert 0 <= int(r["fixed_pass"]) <= int(r["fixed_n"]) <= 5
        else:
            assert not r["fixed_pass"] and not r["fixed_n"]
        scores[m][q] = r
    assert len(metadata) == tasks
    assert Counter(v[0] for v in metadata.values()) == ORIGINS[split]
    assert len({s[1] for s in metadata.values()}) == contests
    assert all(group.keys() == metadata.keys() for group in scores.values())
    if split == "ab":
        assert sum(int(s[2]) for s in metadata.values()) == 1072
        assert sum(int(s[2]) > 0 for s in metadata.values()) == 241
    return scores


def rate(r, label):
    return r[label].count("1") / len(r[label])


def contrast(group, left, right, reps=10000):
    """Compare two strategies on identical first attempts and public failures."""
    bins = defaultdict(list)
    for q in sorted(group):
        row = group[q]
        a, b = rate(row, left), rate(row, right)
        bins[row["contest"]].append((a, b, a, b))
    delta = 100 * sum(rate(r, right) - rate(r, left) for r in group.values()) / len(group)
    return delta, bootstrap(bins.values(), 43, reps)[2]


def report(path, split, reps=10000):
    scores = read_scores(path, split)
    print(split, "first / repair / rewrite / again / fixed (%)")
    for name, group in scores.items():
        rows = list(group.values())
        def pct(label):
            if not rows[0][label]:
                return "-"
            return f"{100 * sum(rate(r, label) for r in rows) / len(rows):.2f}"
        fixed = [int(r["fixed_pass"]) / int(r["fixed_n"]) for r in rows if int(r["fixed_n"] or 0)]
        print(name, *[pct(k) for k in MODES], f"{100 * sum(fixed) / len(fixed):.2f}" if fixed else "-")
    for name in ("base", "grpo", "dpo43"):
        group = scores[name]
        by_source = defaultdict(list)
        for r in group.values():
            by_source[r["origin"]].append(r)
        for source, rs in sorted(by_source.items()):
            hits = sum(r["first"].count("1") for r in rs)
            greedy = sum(r["first"][0] == "1" for r in rs)
            print(name, source, f"first {hits}/{len(rs)*SIZES[split][2]}, greedy {greedy}/{len(rs)}")
    if split == "new":
        for strategy in ("rewrite", "again"):
            diff, (lo, hi) = contrast(scores["dpo43"], "repair", strategy, reps)
            print(f"dpo43 {strategy} vs repair, pp {diff:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    for ref in ("grpo", "base"):
        clusters = defaultdict(list)
        metrics = ("first", "repair" if split != "solo" else "first")
        for q in sorted(scores[ref]):
            x, y = scores[ref][q], scores["dpo43"][q]
            clusters[x["contest"]].append(tuple(rate(row, k) for k in metrics for row in (x, y)))
        ci = bootstrap(clusters.values(), 43, reps)
        for i, label in enumerate(dict.fromkeys(metrics)):
            delta = sum(rate(scores["dpo43"][q], label) - rate(r, label)
                        for q, r in scores[ref].items()) * 100 / len(scores[ref])
            lo, hi = ci[3*i + 2]
            print(f"dpo43 vs {ref}, {label}, pp {delta:+.2f} [{lo:+.2f}, {hi:+.2f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=Path(__file__).with_suffix(".csv"))
    parser.add_argument("--split", choices=list(SIZES))
    args = parser.parse_args()
    for split in [args.split] if args.split else SIZES:
        report(args.path, split)
