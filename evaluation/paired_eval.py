#!/usr/bin/env python3
"""Paired first-answer and closed-loop evaluation from two JSONL files.

One row per question and trial, e.g.
{"id":"p1","source":"A","contest":"7","trial":0,"first":false,"final":true}

Use the same globally unique question IDs and trial IDs in both files.
"final" is the observed end-to-end outcome, including retained first passes.
Pass --expected-questions and --expected-trials to detect omissions shared by
both files. For an intentionally unbalanced design use --allow-unequal-trials.
"""
import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path


def load(path):
    records = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            where = f"{path}:{line_no}"
            try:
                row = json.loads(line)
            except ValueError as error:
                raise ValueError(f"{where}: invalid JSON ({error})") from error
            if not isinstance(row, dict):
                raise ValueError(f"{where}: expected a JSON object")
            for field in ("source", "contest", "id"):
                value = row.get(field)
                if field == "id" and type(value) is int:
                    continue
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{where}: invalid or absent {field}")
            if type(row.get("trial")) is not int:
                raise ValueError(f"{where}: trial must be an integer")
            for field in ("first", "final"):
                if type(row.get(field)) is not bool:
                    raise ValueError(f"{where}: {field} must be a boolean")
            if row["first"] and not row["final"]:
                raise ValueError(f"{where}: a first pass must remain a final pass")
            key = row["id"], row["trial"]
            if key in records:
                raise ValueError(f"{where}: duplicate (id, trial) {key!r}")
            records[key] = row
    if not records:
        raise ValueError(f"{path}: no records")
    return records


def pair(base, candidate, expected_questions, expected_trials, allow_unequal_trials):
    if base.keys() != candidate.keys():
        missing = base.keys() - candidate.keys()
        extra = candidate.keys() - base.keys()
        example = next(iter(missing or extra))
        raise ValueError(f"candidate missing {len(missing)} pairs, {len(extra)} extra; "
                         f"example of unpaired (id, trial) {example!r}")
    trials, clusters = defaultdict(list), {}
    for key in base:
        qid, trial = key
        trials[qid].append(trial)
        for row in (base[key], candidate[key]):
            cluster = row["source"], row["contest"]
            if clusters.setdefault(qid, cluster) != cluster:
                raise ValueError(f"{qid!r}: inconsistent source or contest")
    if expected_questions is not None and len(trials) != expected_questions:
        raise ValueError(f"expected {expected_questions} questions, found {len(trials)}")
    reference = set(next(iter(trials.values())))
    scores = {}
    for qid in sorted(trials, key=repr):
        n = len(trials[qid])
        if expected_trials is not None and n != expected_trials:
            raise ValueError(f"{qid!r}: expected {expected_trials} trials, found {n}")
        if not allow_unequal_trials and set(trials[qid]) != reference:
            raise ValueError(f"{qid!r}: trial IDs differ between questions")
        scores[qid] = tuple(
            sum(model[qid, t][metric] for t in trials[qid]) / n
            for metric in ("first", "final") for model in (base, candidate)
        )
    return scores, clusters, sorted({len(ts) for ts in trials.values()})


def interval(values):
    values.sort()

    def quantile(p):
        index = (len(values) - 1) * p
        lower = int(index)
        return round(values[lower] + (index - lower) *
                     (values[math.ceil(index)] - values[lower]), 6)

    return [quantile(0.025), quantile(0.975)]


def bootstrap(groups, seed, resamples):
    # Draw whole groups with replacement. In a contest draw, each question
    # retains unit weight and the total number of questions can vary.
    totals = [(len(g), *(math.fsum(col) for col in zip(*g))) for g in groups]
    if len(totals) < 2:
        return [None] * 6  # A single cluster provides no between-cluster variation.
    rng = random.Random(seed)
    distributions = [[] for _ in range(6)]
    for _ in range(resamples):
        draw = rng.choices(totals, k=len(totals))
        n, a, b, c, d = map(math.fsum, zip(*draw))
        for samples, total in zip(distributions, (a, b, b - a, c, d, d - c)):
            samples.append(100 * total / n)
    return [interval(samples) for samples in distributions]


def compare(baseline, candidate, *, seed=42, resamples=10000,
            expected_questions=None, expected_trials=None, allow_unequal_trials=False):
    if resamples < 2:
        raise ValueError("at least two bootstrap replicates required")
    base = load(baseline)
    scores, clusters, trial_counts = pair(base, load(candidate), expected_questions,
                                         expected_trials, allow_unequal_trials)
    contests = defaultdict(list)
    for qid, score in scores.items():
        contests[clusters[qid]].append(score)
    report = {
        "questions": len(scores), "contests": len(contests), "paired_rows": len(base),
        "trial_counts_per_question": trial_counts,
        "bootstrap": {"seed": seed, "resamples": resamples, "method": "paired percentile",
                      "cluster_key": ["source", "contest"], "null_ci": "fewer than two units"},
    }
    ci = {
        "question": bootstrap([[s] for s in scores.values()], seed, resamples),
        "contest": bootstrap(contests.values(), seed + 1, resamples),
    }
    for i, metric in enumerate(("first", "final")):
        pairs = [s[2*i:2*i+2] for s in scores.values()]
        a, b = (math.fsum(col) for col in zip(*pairs))
        names = ("baseline_pct", "candidate_pct", "delta_pp")
        report[metric] = {
            **{key: round(100 * value / len(scores), 6)
               for key, value in zip(names, (a, b, b - a))},
            "question_wins": sum(y > x for x, y in pairs),
            "question_losses": sum(y < x for x, y in pairs),
            "question_ties": sum(y == x for x, y in pairs),
            "ci95": {unit: dict(zip(names, bounds[3*i:3*i+3])) for unit, bounds in ci.items()},
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--expected-questions", type=int)
    parser.add_argument("--expected-trials", type=int)
    parser.add_argument("--allow-unequal-trials", action="store_true")
    try:
        print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
