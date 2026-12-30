"""Small CPU checks using synthetic tokens. No weights or dataset required."""

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from . import grpo, supervised
from .model import Adapt


class CharacterTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"]

    def encode(self, text, **kwargs):
        return list(map(ord, text))


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(10, 4)
        self.lm_head = Adapt(nn.Linear(4, 10).requires_grad_(False))

    def model(self, input_ids, **kwargs):
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))


class Objectives(unittest.TestCase):
    def test_edit_mask(self):
        row = {"problem": "x", "code": "abc", "target": "ac", "feedback": "x"}
        ex = supervised.encode(CharacterTokenizer(), row, 4)
        self.assertEqual(ex["first"], 1)
        self.assertEqual(ex["bad"], ord("b"))
        self.assertEqual(ex["edit"], 1)
        self.assertEqual(ex["weights"][-ex["n"] :][:2], [1, 4])
        self.assertTrue(all(x == -100 for x in ex["labels"][: -ex["n"]]))
        with self.assertRaises(ValueError):
            supervised.encode(CharacterTokenizer(), dict(row, target="abc"), 4)

    def test_sft_microbatches(self):
        torch.manual_seed(17)
        model = ToyModel()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        batch = [
            {
                "ids": [0, 1, i],
                "labels": [-100, -100, i],
                "n": 1,
                "weights": [0, 0, i],
                "edit": 1,
                "first": 0,
                "bad": 6,
                "total": i,
            }
            for i in (2, 4)
        ]
        a = supervised.grad(model, opt, batch, 100, 0.02, "cpu")
        before = model.lm_head.b.weight.grad.clone()
        b = supervised.grad(model, opt, batch, 3, 0.02, "cpu")
        self.assertGreater(a["ul"], 0)
        self.assertAlmostEqual(a["loss"], b["loss"], places=5)
        torch.testing.assert_close(before, model.lm_head.b.weight.grad)

    def test_rewards(self):
        rec = [
            {"id": "1", "code": "x", "truncated": False},
            {"id": "2", "code": "x", "truncated": True},
        ]
        self.assertEqual(
            grpo.score(rec, lambda _: {"1": True, "2": True}), [True, False]
        )
        with self.assertRaises(ValueError):
            grpo.score(rec, lambda _: {"1": True})

    def test_grpo_updates(self):
        adv, mixed = grpo.advantages(torch.tensor([[1.0, 0.0], [1.0, 1.0]]))
        self.assertEqual(mixed, [0])
        self.assertEqual(adv.tolist(), [1.0, -1.0, 0.0, 0.0])
        torch.manual_seed(17)
        net = ToyModel()
        params = dict(net.named_parameters())
        opt = torch.optim.SGD(net.parameters(), lr=0.1)
        z = torch.tensor([[0, 1, 2, 3], [0, 1, 4, 0], [0, 1, 5, 0], [0, 1, 5, 0]])
        good = torch.tensor([[1, 1], [1, 0], [1, 0], [1, 0]], dtype=torch.bool)
        old = torch.zeros_like(good, dtype=torch.float32)
        args = net, opt, params, z, 2, z.ne(0), z[:, 2:], good, adv, mixed, old
        first = grpo.update(*args, 0, 2)
        self.assertEqual(first["tokens"], 3)
        self.assertEqual(first["max_ratio"], 1)
        frozen = old.clone()
        second = grpo.update(*args, 1, 2)
        self.assertGreater(second["max_ratio"], 1)
        torch.testing.assert_close(frozen, old)


if __name__ == "__main__":
    unittest.main()
