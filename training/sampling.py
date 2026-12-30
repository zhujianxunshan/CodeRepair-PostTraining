"""Online generation with a forced opening fence and a per-sequence stop mask."""

from functools import lru_cache

import torch
from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

from .model import template

dev = "cuda:0"
ticks = chr(96) * 3

eos = [151645, 151643]


@lru_cache(None)
def tables(tok):
    # Count fence runs across tokenizer splits including pieces like <two ticks><tick LF>.
    v = tok.get_vocab()
    data = [[0] * len(tok) for _ in range(4)]
    for x, i in v.items():
        if chr(96) in x:
            data[0][i] = len(x) - len(x.lstrip(chr(96)))
            data[1][i] = len(x) - len(x.rstrip(chr(96)))
            data[2][i] = int(not x.strip(chr(96)))
            data[3][i] = int(ticks in x)
    return torch.tensor(data, dtype=torch.int32, device=dev)


class Closed(StoppingCriteria):
    def __init__(self, tok, width, n):
        self.width = width
        self.maps = tables(tok)
        self.endcount = torch.zeros(n, dtype=torch.int32, device=dev)
        self.done = torch.zeros(n, dtype=torch.int32, device=dev)

    def __call__(self, input_ids, scores, **kw):
        val = input_ids[:, -1]
        left, right, only, body = self.maps[:, val].unbind(0)
        complete = (
            (left + self.endcount >= 3)
            | (body == 1)
            | (val == 151643)
            | (val == 151645)
        )
        self.endcount = torch.where(only == 1, self.endcount + right, right)
        self.done = torch.where(
            complete & (self.done == 0), input_ids.shape[-1] - self.width, self.done
        )
        return self.done != 0


def generate(tok, net, ps, temp=0, budget=768, top_p=1.0):
    strings = [template(tok, p) for p in ps]
    x = tok(strings, padding=True, return_tensors="pt", add_special_tokens=False).to(
        dev
    )
    w = x.input_ids.shape[1]
    cfg = GenerationConfig(
        max_new_tokens=budget,
        do_sample=bool(temp),
        **({"temperature": temp, "top_k": 0, "top_p": top_p} if temp else {}),
        eos_token_id=eos,
        pad_token_id=151643,
        use_cache=True,
    )
    stop = Closed(tok, w, len(ps))
    with torch.no_grad():
        z = net.generate(
            **x, generation_config=cfg, stopping_criteria=StoppingCriteriaList([stop])
        )
    y = z[:, w:]
    count = torch.where(stop.done > 0, stop.done, y.shape[1])
    valid = torch.arange(y.shape[1], device=dev)[None, :] < count[:, None]
    records = []
    for p, ids, n, m in zip(
        ps, y.tolist(), count.tolist(), x.attention_mask.sum(1).tolist()
    ):
        a = tok.decode(ids[:n], skip_special_tokens=True)
        closed = ticks in a
        code = a.split(ticks, 1)[0].strip()
        truncated = not closed and ids[n - 1] not in eos
        assert not truncated or n == budget, (n, budget, ids[-3:])
        records.append(
            {
                "id": p["id"],
                "code": code,
                "tokens_in": m,
                "tokens_out": n,
                "closed": closed,
                "truncated": truncated,
            }
        )
    return records, x, z, y, valid
