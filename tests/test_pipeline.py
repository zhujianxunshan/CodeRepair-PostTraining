"""Small, synthetic checks. No candidate code is evaluated."""

import unittest
from pathlib import Path
from fractions import Fraction

from data_pipeline.select_pairs import ORIGINS, select, draw
from evaluation.recompute import load_counts, score, GROUPS, REFERENCE


def example(key, task, origin=0):
    return dict(task=task, key=key, origin=ORIGINS[origin], problem="test " + task,
                code="source " + key, feedback="failed", target="repair " + key,
                target_ast=key, split="train", verified=True)


class Selection(unittest.TestCase):
    def test_unique_across_origins_and_order_independent(self):
        pool = [example("a", "1"), example("a", "1", 1),
                example("b", "2", 1), example("c", "1", 2)]
        picked = select(pool, (1, 1, 1))
        self.assertEqual([r["key"] for r in picked], ["a", "b", "c"])
        self.assertEqual(picked, select(pool[::-1], (1, 1, 1)))
        with self.assertRaises(ValueError):
            select(pool, (1, 2, 1))

    def test_task_diversity(self):
        rows = [example("a", "1"), example("b", "1"), example("c", "2")]
        self.assertEqual({r["task"] for r in draw(rows, 2, "test")}, {"1", "2"})

    def test_reject_contamination(self):
        for overrides in (dict(split="test"), dict(verified=False), dict(target="source a")):
            with self.assertRaises(ValueError):
                select([dict(example("a", "1"), **overrides)], (1, 0, 0))


class Evaluation(unittest.TestCase):
    def test_aggregation(self):
        rows = [{"failures": 1, "a": 1}, {"failures": 5, "a": 1}]
        self.assertEqual(score(rows, ("a",)), (2, 6, Fraction(3, 5), Fraction(1, 3)))

    def test_published_counts(self):
        counts = load_counts(Path(__file__).resolve().parents[1] / "evaluation/counts.csv")
        for label, cols in GROUPS.items():
            hits, _, macro, _ = score(counts, cols)
            self.assertEqual((hits, f"{float(macro):.2%}"), REFERENCE[label])
