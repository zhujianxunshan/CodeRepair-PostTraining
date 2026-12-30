import torch
import unittest
from .preference import logps, step, objective, frozen
from .test_objectives import ToyModel


class Preference(unittest.TestCase):
    def test_grad(self):
        s = torch.tensor([[-4., -3.]], requires_grad=True)
        loss, margin = objective(s, s.detach(), torch.tensor([[2, 1]]), .1, 0.)
        self.assertEqual(margin.item(), 0.)
        loss.backward()
        torch.testing.assert_close(s.grad, torch.tensor([[-.05, .05]]))

    def test_logps(self):
        torch.manual_seed(3)
        net = ToyModel()
        net.emb = torch.nn.Embedding(151644, 4)
        params = dict(net.named_parameters())
        ref = {k: v.detach().clone() for k, v in params.items()}
        opt = torch.optim.SGD(params.values(), lr=.02)
        group = [[dict(ids=[1, 2, 3, 4], labels=[-100, -100, 3, 4]),
                  dict(ids=[1, 2, 5], labels=[-100, -100, 5])]]
        old, lengths = logps(net, group, "cpu")
        self.assertEqual(lengths.tolist(), [[2, 1]])
        info = step(net, params, ref, opt, group, .1, .1, "cpu")
        self.assertEqual(info["margin"], 0.)
        after = logps(net, group, "cpu")[0]
        self.assertGreater((after[0, 0]-after[0, 1]).item(), (old[0, 0]-old[0, 1]).item())
        with frozen(params, ref):
            torch.testing.assert_close(old, logps(net, group, "cpu")[0])
        torch.testing.assert_close(after, logps(net, group, "cpu")[0])
