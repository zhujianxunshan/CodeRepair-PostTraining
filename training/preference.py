"""First-answer DPO with a frozen copy of the initialization adapter."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from .joint import read
from .model import load, restore, save
from .output import check_output
from .supervised import encode


def objective(scores, reference, lengths, beta, anchor):
    """Each row is [chosen, rejected]. Scores are answer log-probability sums."""
    relative = scores - reference
    margin = beta * (relative[:, 0] - relative[:, 1])
    return F.softplus(-margin) - anchor * scores[:, 0] / lengths[:, 0], margin


@contextmanager
def frozen(params, reference):
    current = {k: p.detach().clone() for k, p in params.items()}
    with torch.no_grad():
        try:
            for k, p in params.items():
                p.copy_(reference[k])
            yield
        finally:
            for k, p in params.items():
                p.copy_(current[k])


def pair(tok, row):
    if row["target"].strip() == row["rejected"].strip():
        raise ValueError("Identical answers")
    return [encode(tok, dict(row, kind="first", target=row[k]), 1)
            for k in ("target", "rejected")]


def logps(net, pairs, device):
    rows = [r for p in pairs for r in p]
    width = max(len(r["ids"]) for r in rows)
    def pad(key, value):
        return torch.tensor([r[key] + [value]*(width-len(r[key])) for r in rows], device=device)
    ids = pad("ids", 151643)
    y = pad("labels", -100)[:, 1:]
    mask = torch.arange(width, device=device)[None, :] < torch.tensor(
        [len(r["ids"]) for r in rows], device=device)[:, None]
    hidden = net.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    keep = y != -100
    logits = net.lm_head(hidden[:, :-1][keep]).float()
    likelihood = -F.cross_entropy(logits, y[keep], reduction="none")
    sums = likelihood.new_zeros(y.shape).masked_scatter(keep, likelihood).sum(1)
    return sums.view(-1, 2), keep.sum(1).view(-1, 2)


def step(net, params, reference, opt, examples, beta, anchor, device):
    micro = []
    for pair_rows in sorted(examples, key=lambda p: max(len(r["ids"]) for r in p)):
        width = max(len(r["ids"]) for r in pair_rows)
        if not micro or (len(micro[-1])+1)*width*2 > 3400 or len(micro[-1]) >= 4:
            micro.append([])
        micro[-1].append(pair_rows)
    opt.zero_grad(set_to_none=True)
    with frozen(params, reference):
        refs = [logps(net, b, device)[0] for b in micro]
    stats = []
    for b, ref in zip(micro, refs):
        score, lengths = logps(net, b, device)
        loss, margin = objective(score, ref, lengths, beta, anchor)
        (loss.sum()/len(examples)).backward()
        stats.append(torch.stack([loss.detach(), margin.detach()], dim=1))
    norm = torch.nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True)
    opt.step()
    avg = torch.cat(stats).mean(0).tolist()
    return dict(loss=avg[0], margin=avg[1], norm=norm.item())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--train", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--parent")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--beta", type=float, default=.1)
    p.add_argument("--anchor", type=float, default=0.)
    args = p.parse_args()
    if args.output.exists() or args.beta <= 0 or args.anchor < 0 or args.batch <= 0 or args.lr <= 0:
        p.error("Invalid output or hyperparameters")
    check_output(args.output, half=True)
    print(vars(args), flush=True)
    tok, net, params = load(args.base, args.seed)
    if args.parent:
        restore(args.parent, params)
    net.eval()
    reference = {k: p.detach().clone() for k, p in params.items()}
    opt = torch.optim.AdamW(params.values(), lr=args.lr, betas=(.9, .95), weight_decay=0.)
    pairs = [pair(tok, r) for r in read(args.train)]
    if not pairs or len(pairs) % args.batch:
        raise ValueError("Expected full batches")
    random.Random(args.seed).shuffle(pairs)
    for i in range(0, len(pairs), args.batch):
        stats = step(net, params, reference, opt, pairs[i:i+args.batch], args.beta, args.anchor, "cuda:0")
        print(json.dumps(dict(step=i//args.batch+1, **stats)), flush=True)
        if i+args.batch == len(pairs)//2:
            save(args.output.with_suffix(".half.safetensors"), params)
    save(args.output, params)


if __name__ == "__main__":
    main()
