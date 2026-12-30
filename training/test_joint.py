import unittest
import torch
from .test_objectives import CharacterTokenizer, ToyModel
from .joint import batches, gradient
from .model import template
from .supervised import encode, grad

class Joint(unittest.TestCase):
    def test_scope(self):
        t = CharacterTokenizer()
        r = dict(problem="read x", code="OLD", feedback="FAIL", target="NEW")
        for mode in ("first", "repair", "rewrite"):
            row = dict(r, kind=mode)
            prompt = template(t, row)
            self.assertEqual("OLD" in prompt, mode == "repair")
            self.assertEqual("FAIL" in prompt, mode != "first")
            self.assertNotIn("NEW", prompt)
            x = encode(t, row, 4)
            self.assertEqual(x["labels"][:len(prompt)], [-100] * len(prompt))
            self.assertEqual(x["bad"] is None, mode != "repair")

    def test_joint(self):
        torch.manual_seed(17)
        net = ToyModel()
        opt = torch.optim.SGD(net.parameters(), lr=0.1)
        def sample(i, retry):
            return dict(ids=[0,1,i], labels=[-100,-100,i], n=1,
                        weights=[0,0,i], total=i, edit=int(retry),
                        first=0 if retry else None, bad=6 if retry else None)
        a, b = [sample(2,False)], [sample(i,True) for i in (3,4,5)]
        def get():
            return net.lm_head.b.weight.grad.clone()
        grad(net,opt,a,16,0,"cpu")
        first = get()
        grad(net,opt,b,16,.02,"cpu")
        retry = get()
        gradient(net,opt,(a,b),3,.02,"cpu")
        torch.testing.assert_close(get(), .25 * first + .75 * retry)

    def test_targets(self):
        rows = [dict(id=i) for i in range(16)]
        def order(n):
            return [r["id"] for pair in batches(rows,17,16,n,4) for group in pair for r in group]
        self.assertEqual(order(0),order(3))
        self.assertEqual(sorted(order(4)),list(range(16)))
