"""Weighted answer-only cross entropy with first-divergence unlikelihood."""

import difflib
import math
import random

import torch
from torch import nn

from .model import template


def encode(tok, r, gain):
    prompt = tok.encode(template(tok, r), add_special_tokens=False)

    def response(code):
        ids = tok.encode(code + "\n```", add_special_tokens=False)
        if 151643 in ids or 151645 in ids:
            raise ValueError("Reserved token in code")
        return ids + [151645]

    answer = response(r["target"])
    if r.get("kind", "repair") != "repair":
        if not r["target"].strip() or len(answer) > 769 or len(prompt) + len(answer) > 3650:
            raise ValueError("Empty target or token budget exceeded")
        return dict(ids=prompt + answer, labels=[-100] * len(prompt) + answer,
                    weights=[0] * len(prompt) + [1.] * len(answer),
                    n=len(answer), total=len(answer), edit=0, first=None, bad=None)
    old = response(r["code"])
    if answer == old or len(answer) > 769 or len(prompt) + len(answer) > 3650:
        raise ValueError("Empty edit or token budget exceeded")
    marked = set()
    for k, s, t, u, v in difflib.SequenceMatcher(
        None, old, answer, autojunk=False
    ).get_opcodes():
        if k != "equal":
            marked.update(range(u, v) if v > u else [min(u, len(answer) - 1)])
    assert marked and answer != old
    assert len(answer) <= 769 and len(answer) + len(prompt) <= 3650
    w = [gain if j in marked else 1.0 for j in range(len(answer))]
    i = next(i for i, (x, y) in enumerate(zip(answer, old)) if x != y)
    return {
        "ids": prompt + answer,
        "labels": [-100] * len(prompt) + answer,
        "weights": [0] * len(prompt) + w,
        "n": len(answer),
        "edit": len(marked),
        "first": i,
        "bad": old[i],
        "total": sum(w),
    }


def grad(net, opt, batch, limit, ul, dev, *, scale=1.0, accumulate=False):
    B = len(batch)
    if not accumulate:
        opt.zero_grad(set_to_none=True)
    n = 0
    loss_sum = 0.0
    raw = 0.0
    neg_sum = 0.0
    micro = 0
    wsum = sum(a["total"] for a in batch)
    nt = sum(a["n"] for a in batch)
    while n < len(batch):
        j = n + 1
        while (
            j < len(batch)
            and (j + 1 - n) * len(batch[j]["ids"]) <= limit
            and j - n < 10
        ):
            j += 1
        data = batch[n:j]
        n = j
        dim = max(len(a["ids"]) for a in data)
        ids = torch.tensor(
            [a["ids"] + [151643] * (dim - len(a["ids"])) for a in data], device=dev
        )
        lab = torch.tensor(
            [a["labels"] + [-100] * (dim - len(a["ids"])) for a in data], device=dev
        )
        attn = (
            torch.arange(dim, device=dev)[None, :]
            < torch.tensor([len(a["ids"]) for a in data], device=dev)[:, None]
        )
        hid = net.model(
            input_ids=ids, attention_mask=attn, use_cache=False
        ).last_hidden_state[:, :-1]
        keep = lab[:, 1:] != -100
        # All non-answer positions including the forced opening fence are masked.
        logits = net.lm_head(hid[keep]).float()
        target = lab[:, 1:][keep]
        weights = torch.tensor(
            [v for a in data for v in a["weights"] if v],
            dtype=torch.float32,
            device=dev,
        )
        assert target.numel() == sum(a["n"] for a in data) == weights.numel()
        ce = nn.functional.cross_entropy(logits, target, reduction="none")
        loss = (ce * weights).sum() / wsum
        raw += ce.detach().sum().item() / nt
        if ul > 0:
            # Additional unlikelihood at the first genuinely different token only.
            loc = []
            z = 0
            for a in data:
                loc.append(z + a["first"])
                z += a["n"]
            y = torch.tensor([a["bad"] for a in data], device=dev)
            bad = logits[loc].softmax(-1).gather(1, y[:, None]).flatten()
            penalty = -torch.log1p(-bad.clamp_max(1 - 1e-6)).sum() / B
            loss = loss + ul * penalty
            neg_sum += penalty.detach().item()
            del bad, penalty
        loss_sum += loss.detach().item()
        (scale * loss).backward()
        del hid, ce, loss, logits, weights, ids, lab
        micro += 1
    return {
        "loss": loss_sum,
        "ce": raw,
        "ul": neg_sum,
        "micro": micro,
        "weight": wsum,
        "targets": nt,
        "edited": sum(x["edit"] for x in batch),
        "tokens": sum(len(x["ids"]) for x in batch),
    }


def run(tok, net, params, data, args):
    B = args.batch
    encoded = [encode(tok, r, args.gain) for r in data]
    random.Random(args.seed).shuffle(encoded)
    opt = torch.optim.AdamW(
        params.values(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01
    )
    net.train()
    total = math.ceil(len(data) / B)
    warm = max(2, round(total * 0.07))
    for step in range(1, total + 1):
        batch = sorted(encoded[(step - 1) * B : step * B], key=lambda x: len(x["ids"]))
        lr = 1e-4 * (
            step / warm
            if step <= warm
            else 0.15
            + 0.85
            * (0.5 + 0.5 * math.cos(math.pi * (step - warm) / max(1, total - warm)))
        )
        for group in opt.param_groups:
            group["lr"] = lr
        msg = grad(net, opt, batch, args.tokens, args.ul, "cuda:0")
        norm = nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
        opt.step()
        print(dict(step=step, lr=lr, norm=norm.item(), **msg), flush=True)
