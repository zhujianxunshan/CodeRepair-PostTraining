"""Report exploratory development runs and extra APPS/TACO draws separately."""
import csv
from collections import Counter, defaultdict
from pathlib import Path


if __package__:
    from .paired_eval import bootstrap
    from .extension import read_scores
else:
    from paired_eval import bootstrap
    from extension import read_scores


def read(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        groups = defaultdict(dict)
        for r in csv.DictReader(stream):
            key = (r['split'], r['model'])
            if r['task'] in groups[key]:
                raise ValueError("Duplicate task in a model run")
            groups[key][r['task']] = r
    return groups


def extra_interval(groups, path):
    """Match the supplemental trials to the original contest clusters."""
    reference = read_scores(path, 'solo')['grpo']
    bins = defaultdict(list)
    for task in sorted(reference):
        rows = [groups['solo', model][task] for model in ('grpo', 'dpo43', 'base')]
        if any(r['origin'] != reference[task]['origin'] for r in rows):
            raise ValueError("Task sources disagree with extension.csv")
        a, b, c = (r['first'].count('1') / 16 for r in rows)
        bins[reference[task]['contest']].append((a, b, c, b))
    lo, hi = bootstrap(bins.values(), 43, 10000)[2]
    print(f"Extra draws, dpo43 vs grpo, 95% interval in pp [{lo:+.2f}, {hi:+.2f}]")


def summarize(groups):
    common = set("base grpo dpo17 dpo43 dpo71".split())
    nine = common | set("lr6_17 lr6_43 lr8_17".split()) | {
        f"{stage}_parent{seed}" for stage in ("grpo", "dpo43") for seed in (43, 71, 101)}
    three = set("sft direct50 mixself directpro dual17 dual29 extra17 extra43".split())
    three.update(f"positive{seed}" for seed in (17, 43, 71))
    three.update(f"n{size}_{seed}" for size in (512, 1024) for seed in (17, 43))
    if set(groups) != {("dev", m) for m in nine | three} | {("solo", m) for m in common}:
        raise ValueError("Unexpected or missing model runs")
    ids = {}
    for (split, model), rows in groups.items():
        if split not in ('dev', 'solo') or ids.setdefault(split, set(rows)) != set(rows):
            raise ValueError("Mismatched task sets")
        dev = split == 'dev'
        if len(rows) != (177 if dev else 96):
            raise ValueError("Unexpected task count")
        if not dev and Counter(r['origin'] for r in rows.values()) != {'apps': 47, 'taco': 49}:
            raise ValueError("Unexpected source count")
        n = len(next(iter(rows.values()))['first'])
        if n != (16 if not dev else 9 if model in nine else 3):
            raise ValueError("Unexpected number of trials")
        fields = ['first']
        if dev:
            fields.append('repair')
            if model in ('base', 'grpo', 'dpo43'):
                fields.extend(['rewrite', 'again'])
        for r in rows.values():
            for field in ['first', 'repair', 'rewrite', 'again']:
                bits = r[field]
                if field not in fields:
                    if bits:
                        raise ValueError("Unexpected verdicts")
                    continue
                if len(bits) != n or set(bits) - set('01') or any(a > b for a, b in zip(r['first'], bits)):
                    raise ValueError("Invalid trial string or lost first pass")
        for width in ([3, 9] if n == 9 else [n]):
            counts = [sum(r[field][:width].count('1') for r in rows.values()) for field in fields]
            print(split, model, len(rows) * width, *counts)
        if not dev:
            for origin in ('apps', 'taco'):
                subset = [r for r in rows.values() if r['origin'] == origin]
                print(origin, model, len(subset) * n, sum(r['first'].count('1') for r in subset))


if __name__ == '__main__':
    print('split model attempts first repair rewrite again')
    groups = read(Path(__file__).with_suffix('.csv'))
    summarize(groups)
    extra_interval(groups, Path(__file__).with_name('extension.csv'))
