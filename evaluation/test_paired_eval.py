"""Synthetic tests for paired_eval.py. Run python3 -B -m unittest evaluation.test_paired_eval from repository root."""
import json
from pathlib import Path
import tempfile
import unittest

from evaluation.paired_eval import compare


def row(qid, first=False, final=False, contest="c", trial=0, source="s"):
    return dict(id=qid, trial=trial, source=source, contest=contest, first=first, final=final)


class TestPairedEval(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(directory.cleanup)
        self.paths = [Path(directory.name) / filename for filename in ("a.jsonl", "b.jsonl")]

    def run_compare(self, a, b, **kwargs):
        for path, rows in zip(self.paths, (a, b)):
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return compare(*self.paths, resamples=500, **kwargs)

    def test_rates_wins_ties_losses(self):
        a = [row(1), row(2, True, True), row(3)]
        b = [row(3, False, True), row(2, False, True), row(1, True, True)]
        result = self.run_compare(a, b, expected_questions=3, expected_trials=1)
        first, final = result["first"], result["final"]
        self.assertEqual(first["baseline_pct"], 33.333333)
        self.assertEqual(first["candidate_pct"], 33.333333)
        self.assertEqual(first["delta_pp"], 0)
        self.assertEqual([first["question_" + x] for x in ("wins", "losses", "ties")], [1, 1, 1])
        self.assertEqual(final["delta_pp"], 66.666667)
        self.assertEqual(final["candidate_pct"], 100)
        self.assertEqual([final["question_" + x] for x in ("wins", "losses", "ties")], [2, 0, 1])
        self.assertIsNone(final["ci95"]["contest"]["delta_pp"])

    def test_trial_means_then_questions(self):
        a = [row("A"), row("B"), row("B", trial=1), row("B", trial=2)]
        b = [dict(r, first=True, final=True) if r["id"] == "A" or r["trial"] == 2
             else r for r in a]
        with self.assertRaisesRegex(ValueError, "trial IDs differ"):
            self.run_compare(a, b)
        result = self.run_compare(a, b, allow_unequal_trials=True)
        self.assertEqual(result["trial_counts_per_question"], [1, 3])
        self.assertEqual(result["first"]["candidate_pct"], 66.666667)
        self.assertEqual(result["final"]["question_wins"], 2)

    def test_bootstrap_paired_deltas_and_contest_resampling(self):
        a = [row(i, i % 2 == 0, i % 2 == 0, contest=str(i // 2)) for i in range(4)]
        b = [dict(r, final=True) for r in a]
        result = self.run_compare(a, b, seed=7)
        self.assertEqual(result, self.run_compare(a[::-1], b, seed=7))
        self.assertEqual(result["first"]["ci95"]["question"]["delta_pp"], [0, 0])
        self.assertEqual(result["final"]["ci95"]["contest"]["delta_pp"], [50, 50])
        self.assertEqual(result["final"]["ci95"]["question"]["delta_pp"], [0, 100])

    def test_distinct_sources_and_contest_sizes(self):
        a = [row("A"), row("B"), row("C", source="other")]
        b = [dict(a[0], final=True), dict(a[1], final=True), a[2]]
        result = self.run_compare(a, b)
        self.assertEqual(result["contests"], 2)
        self.assertEqual(result["final"]["delta_pp"], 66.666667)
        self.assertEqual(result["final"]["ci95"]["contest"]["delta_pp"], [0, 100])

    def test_reject_bad_data(self):
        a, b = row("a"), row("b")
        for left, right in (([], []), ([a], [b]), ([a, b], [b]), ([a, a], [a]),
                            ([a], [a, a]), ([a], [dict(a, source="x")]),
                            ([a], [dict(a, contest="z")]), ([a], [dict(a, trial=True)]),
                            ([a], [dict(a, first=True)]), ([a], [dict(a, first=0)]), ([a], [dict(a, final="true")]),
                            ([a], [dict(a, id="")]), ([a], [dict(a, source=None)]),
                            ([a], [dict(a, contest=0)]), ([a], [dict(a, trial=1)])):
            with self.subTest(left=left, right=right), self.assertRaises(ValueError):
                self.run_compare(left, right)
        mixed = [a, dict(a, trial=1, contest="y")]
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self.run_compare(mixed, mixed)
        for kwargs in (dict(expected_questions=2), dict(expected_trials=2)):
            with self.assertRaisesRegex(ValueError, "expected"):
                self.run_compare([a], [a], **kwargs)


if __name__ == "__main__":
    unittest.main()
