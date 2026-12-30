from unittest import TestCase

from data_pipeline.select_preferences import choose


def sample(code, ok, task="a", length=12, **kw):
    row = dict(id=task, problem="Synthetic", code=code, tokens_out=length,
               split="train", eligible=True, checks=2, public_ok=ok,
               status="pass" if ok else "wrong_answer")
    return dict(row, **kw)


class Pairs(TestCase):
    def test_prefer_similar_hard_negative(self):
        pool = [sample("x=1", True), sample("x=2", False),
                sample("x=3", False, length=13, public_ok=True, checks=1)]
        self.assertEqual(choose(pool, 1)[0]["rejected"], "x=3")
        with self.assertRaises(ValueError):
            choose([pool[0], dict(pool[1], tokens_out=40)], 1)

    def test_round_robin_and_ast(self):
        pool = [sample(f"v={i}", i % 2 == 0, task="ab"[i//4]) for i in range(8)]
        pairs = choose(pool, 4)
        self.assertEqual(choose(pool[::-1], 4), pairs)
        self.assertEqual({p["id"] for p in pairs[:2]}, {"a", "b"})
        with self.assertRaises(ValueError):
            choose(pool + [sample("v = 1 # repeat", False), sample("v=10", True)], 5)
        with self.assertRaises(ValueError):
            choose([sample("v = 0", False), pool[0]], 1)

    def test_require_training_evidence(self):
        a, b = sample("x=1", True), sample("x=0", False)
        for change in [dict(split="test"), dict(eligible=False), dict(checks=1),
                       dict(tokens_out=0), dict(status="runtime_error")]:
            with self.assertRaises(ValueError):
                choose([a, dict(b, **change)], 1)
