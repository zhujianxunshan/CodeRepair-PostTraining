"""Joint first-answer and repair training on execution-checked targets."""
import argparse
import gzip
import json
import math
import random
import time
from pathlib import Path

import torch
from torch import nn

from .model import load, restore, save
from .output import check_output
from .supervised import encode, grad


def read(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as src:
        return [json.loads(line) for line in src]


def batches(rows, seed, count, first, batch, pool=None, retry="repair"):
    if not (0 <= first <= batch and 0 < count <= len(rows) and count % batch == 0):
        raise ValueError("Use full batches without replacement")
    order = list(rows)
    random.Random(seed).shuffle(order)
    if pool is not None:
        pool = list(pool)
        random.Random(seed + 1000).shuffle(pool)
        if len(pool) < first * (count // batch):
            raise ValueError("Insufficient replay targets")
    for start in range(0, count, batch):
        group = order[start:start+batch]
        k = start // batch * first
        fresh = group[:first] if pool is None else pool[k:k+first]
        yield ([dict(x, kind="first") for x in fresh],
               [dict(x, kind=retry) for x in group[first:]])


def gradient(net, opt, groups, limit, penalty, device):
    """Separate token means. The task weights are their fractions of the batch."""
    total = sum(map(len, groups))
    if total == 0:
        raise ValueError("Empty batch")
    stats = {}
    for name, examples in zip(("first", "retry"), groups):
        if not examples:
            continue
        batch = sorted(examples, key=lambda x: len(x["ids"]))
        stats[name] = grad(net, opt, batch, limit,
                           penalty if batch[0]["first"] is not None else 0.0,
                           device, scale=len(batch)/total, accumulate=bool(stats))
    return stats


def train(tok, net, params, args):
    rows = read(args.train)
    pool = read(args.pool) if args.pool else None
    if args.student:
        pool = [r for r in pool if r["origin"].startswith("student")]
    stream = batches(rows, args.seed, args.count, args.first, args.batch, pool, args.retry)
    optimizer = torch.optim.AdamW(params.values(), lr=args.lr, betas=(0.9, 0.95),
                                  weight_decay=0.01)
    net.train()
    total = args.count // args.batch
    warm = max(2, round(total * .07))
    start = time.time()
    limit = args.tokens
    for i, groups in enumerate(stream, 1):
        lr = args.lr * (i / warm if i <= warm else
                        .575 + .425 * math.cos(math.pi * (i-warm) / max(1, total-warm)))
        for g in optimizer.param_groups:
            g["lr"] = lr
        pair = [[encode(tok, r, args.gain) for r in group] for group in groups]
        while True:
            try:
                stats = gradient(net, optimizer, pair, limit, args.ul, "cuda:0")
                break
            except torch.cuda.OutOfMemoryError:
                optimizer.zero_grad(set_to_none=True)
                if limit <= 1600:
                    raise
                limit = max(1600, int(limit * .74))
            torch.cuda.empty_cache()
        norm = nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True)
        optimizer.step()
        print(json.dumps(dict(step=i, seconds=time.time()-start, norm=norm.item(),
                              lr=lr, limit=limit, **stats)), flush=True)
        if args.half and i == total // 2:
            save(args.output.with_suffix(".half.safetensors"), params)
    save(args.output, params)
    net.eval()


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--train", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--init")
    p.add_argument("--pool")
    p.add_argument("--student", action="store_true")
    p.add_argument("--half", action="store_true")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--count", type=int, default=8192)
    p.add_argument("--first", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--tokens", type=int, default=4150)
    p.add_argument("--gain", type=float, default=4.)
    p.add_argument("--ul", type=float, default=.02)
    p.add_argument("--retry", choices=("repair", "rewrite"), default="repair")
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    if args.output.exists() or (args.student and not args.pool):
        raise ValueError("Use a fresh output path and provide the requested pool")
    check_output(args.output, half=args.half)
    print(vars(args), flush=True)
    tok, net, params = load(args.base, args.seed)
    if args.init:
        restore(args.init, params)
    train(tok, net, params, args)
