import unittest
from .dual import schedule


class Schedule(unittest.TestCase):
    def test_composition(self):
        src = [{"id": str(i)} for i in range(8)]
        for n in range(5):
            batches = list(schedule(src, src, 13, 2, 4, n))
            self.assertEqual(batches, list(schedule(src, src, 13, 2, 4, n)))
            for batch in batches:
                self.assertEqual([r["kind"] for r in batch], ["first"]*n + ["repair"]*(4-n))
            self.assertEqual(len({(r["id"], r["kind"]) for b in batches for r in b}), 8)
        self.assertNotIn("kind", src[0])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            list(schedule([], [], 17, 2, 6, 5))
        with self.assertRaises(ValueError):
            list(schedule([], [], 17, 0, 4, 5))
