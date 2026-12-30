"""On-policy training with first-answer and repair prompts in each update."""
import argparse
import importlib
import json
import random
from pathlib import Path

import torch

from .grpo import advantages, score, update
from .joint import read
from .model import load, restore, save
from .output import check_output
from .sampling import generate


def schedule(first, repair, seed, steps, batch, fresh):
    """Sample without replacement within each prompt type."""
    if not 0 <= fresh <= batch or steps < 1 or batch < 1:
        raise ValueError("Invalid schedule")
    groups = []
    for dataset, size, kind in [(first, fresh, "first"), (repair, batch-fresh, "repair")]:
        rows = list(dataset)
        if len(rows) < steps * size:
            raise ValueError("Not enough prompts")
        random.Random(seed + len(groups)).shuffle(rows)
        groups.append([[dict(r, kind=kind) for r in rows[i*size:(i+1)*size]]
                       for i in range(steps)])
    for a, b in zip(*groups):
        yield a + b


def train(tok, net, params, batches, args, judge):
    optimizer = torch.optim.AdamW(params.values(), lr=args.lr, betas=(.9, .95), weight_decay=0.)
    net.eval()
    learned = 0
    for index, prompts in enumerate(batches):
        n = args.samples
        group = [dict(r, id=f"{index}:{i}:{j}")
                 for i, r in enumerate(prompts) for j in range(n)]
        torch.manual_seed(7211000 + 1000 * args.seed + index)
        rec, x, z, y, good = generate(tok, net, group, temp=.8, budget=768)
        for i, item in enumerate(rec):
            source = prompts[i//n]
            item.update(state_id=source["id"], kind=source["kind"])
        rewards = torch.tensor(score(rec, judge), device=y.device, dtype=torch.float32)
        rewards = rewards.reshape(len(prompts), n)
        adv, mixed = advantages(rewards)
        attn = torch.cat((x.attention_mask, good.long()), 1)
        old = torch.zeros_like(y, dtype=torch.float32)
        iterations = [update(net, optimizer, params, z, x.input_ids.shape[1], attn, y,
                             good, adv, mixed, old, e, n) for e in range(2)]
        learned += len(mixed)
        print(json.dumps(dict(step=index+1, positive=rewards.sum(1).int().tolist(),
                              mixed=len(mixed), iterations=iterations)), flush=True)
        if index+1 == args.steps//2 and learned:
            save(args.output.with_suffix(".half.safetensors"), params)
    if not learned:
        raise RuntimeError("No informative group")
    save(args.output, params)


def main():
    p = argparse.ArgumentParser()
    for field in ["base", "first", "repair", "judge"]:
        p.add_argument("--"+field, required=True)
    p.add_argument("--parent")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=48)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--fresh", type=int, default=4)
    p.add_argument("--samples", type=int, default=6)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()
    if args.samples < 2 or args.output.exists() or args.lr <= 0:
        p.error("Need two or more samples, positive learning rate and a new output")
    check_output(args.output, half=True)
    print(vars(args), flush=True)
    judge = importlib.import_module(args.judge).score
    batches = schedule(read(args.first), read(args.repair), args.seed, args.steps, args.batch, args.fresh)
    tok, net, params = load(args.base, args.seed)
    if args.parent:
        restore(args.parent, params)
    train(tok, net, params, batches, args, judge)


if __name__ == "__main__":
    main()
