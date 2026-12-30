"""Positive-only control with the same starting adapter, example order and updates as DPO."""
import argparse
import json
from pathlib import Path
import random

import torch

from .joint import read
from .model import load, restore, save
from .output import check_output
from .supervised import encode, grad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--train", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--batch", type=int, default=16)
    opts = parser.parse_args()
    if opts.output.exists() or opts.lr <= 0 or opts.batch <= 0:
        parser.error("Use a new output path and positive hyperparameters")
    check_output(opts.output, half=False)
    print(vars(opts), flush=True)
    tok, net, params = load(opts.base, opts.seed)
    restore(opts.parent, params)
    net.eval()
    opt = torch.optim.AdamW(params.values(), lr=opts.lr, betas=(.9, .95), weight_decay=0.)
    items = [encode(tok, dict(row, kind="first"), 1) for row in read(opts.train)]
    if not items or len(items) % opts.batch:
        raise ValueError("Expected full batches")
    random.Random(opts.seed).shuffle(items)
    for i in range(0, len(items), opts.batch):
        batch = sorted(items[i:i+opts.batch], key=lambda item: len(item["ids"]))
        stats = grad(net, opt, batch, 3400, 0., "cuda:0")
        norm = torch.nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True)
        opt.step()
        print(json.dumps(dict(step=i//opts.batch+1, norm=norm.item(), **stats)), flush=True)
    save(opts.output, params)


if __name__ == "__main__":
    main()
