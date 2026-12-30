"""On-policy GRPO. The trusted judge client returns a mapping from candidate IDs to booleans."""

import torch
from torch import nn

from .sampling import generate


def advantages(rewards):
    stdev = rewards.std(1, unbiased=False, keepdim=True)
    adv = ((rewards - rewards.mean(1, keepdim=True)) / stdev.clamp_min(1e-6)).flatten()
    mixed = stdev.flatten().nonzero().flatten().tolist()
    return adv, mixed


def score(candidates, judge):
    results = judge(candidates)
    if (
        not isinstance(results, dict)
        or set(results) != {r["id"] for r in candidates}
        or any(type(b) is not bool for b in results.values())
    ):
        raise ValueError("Judge must return one boolean per candidate ID")
    return [
        bool(results[r["id"]] and not r["truncated"] and r["code"].strip())
        for r in candidates
    ]


def update(
    net, opt, params, z, w, attn, y, good, adv, mixed, old, epoch, G, tau=0.8, clip=0.2
):
    opt.zero_grad(set_to_none=True)
    lossval = 0.0
    div = 0.0
    clipped = 0
    nt = 0
    ratio_min = 1.0
    ratio_max = 1.0
    for g in mixed:
        width = 2 if z.size(1) <= 1950 else 1
        for first in range(g * G, (g + 1) * G, width):
            sl = slice(first, min(first + width, (g + 1) * G))
            # Remove surplus padding on both sides. Duplicate samples within a group share exactly the same prompt.
            lead = int((attn[first, :w] == 0).sum())
            n = int(good[sl].sum(1).max())
            valid = good[sl, :n]
            ids = z[sl, lead : w + n]
            mask = attn[sl, lead : w + n]
            assert mask[:, 0].all()
            out = net.model(
                input_ids=ids, attention_mask=mask, use_cache=False
            ).last_hidden_state[:, w - lead - 1 : -1]
            state = out[valid]
            logits = net.lm_head(state).float() / tau
            logp = -nn.functional.cross_entropy(
                logits, y[sl, :n][valid], reduction="none"
            )
            if epoch == 0:
                old[sl, :n][valid] = logp.detach()
            logratio = (logp - old[sl, :n][valid]).clamp(-18.0, 18.0)
            ratio = logratio.exp()
            weight = adv[sl, None].expand_as(valid)[valid]
            count = valid.sum(1, keepdim=True).expand_as(valid)[valid]
            gain = torch.minimum(
                ratio * weight, ratio.clamp(1 - clip, 1 + clip) * weight
            )
            loss = -(gain / count).sum() / (len(mixed) * G)
            loss.backward()
            with torch.no_grad():
                lossval += loss.item()
                div += (ratio - 1 - logratio).sum().item()
                clipped += int(((ratio - 1).abs() > clip).sum())
                nt += ratio.numel()
                ratio_min = min(ratio_min, ratio.min().item())
                ratio_max = max(ratio_max, ratio.max().item())
            del ids, mask, out, state, logits, logp, logratio, ratio, loss, gain
    if not mixed:
        return {"updated": False}
    assert nt == sum(int(good[i * G : (i + 1) * G].sum()) for i in mixed)
    if epoch == 0:
        assert clipped == 0 and ratio_min == ratio_max == 1.0
    norm = nn.utils.clip_grad_norm_(
        params.values(), 1.0, error_if_nonfinite=True
    ).item()
    opt.step()
    return {
        "updated": True,
        "norm": norm,
        "tokens": nt,
        "loss": lossval,
        "clip_fraction": clipped / nt,
        "kl_estimate": div / nt,
        "min_ratio": ratio_min,
        "max_ratio": ratio_max,
    }


def run(tok, net, params, data, args, judge):
    net.eval()
    opt = torch.optim.AdamW(
        params.values(), lr=5e-6, betas=(0.9, 0.95), weight_decay=0.0
    )
    G = args.samples
    tau = 0.8
    learned = 0
    for step, offset in enumerate(range(0, len(data), args.batch)):
        group = data[offset : offset + args.batch]
        ps = [
            dict(row, id=f"{step}:{i}:{j}")
            for i, row in enumerate(group)
            for j in range(G)
        ]
        torch.manual_seed(7211000 + 1000 * args.seed + step)
        rec, x, z, y, good = generate(tok, net, ps, tau, budget=768)
        for i, candidate in enumerate(rec):
            candidate["state_id"] = group[i // G]["id"]
        rewards = torch.tensor(
            score(rec, judge), device=y.device, dtype=torch.float32
        ).reshape(len(group), G)
        adv, mixed = advantages(rewards)
        attn = torch.cat((x.attention_mask, good.long()), 1)
        old = torch.zeros_like(y, dtype=torch.float32)
        results = [
            update(
                net,
                opt,
                params,
                z,
                x.input_ids.shape[1],
                attn,
                y,
                good,
                adv,
                mixed,
                old,
                e,
                G,
                tau,
            )
            for e in range(2)
        ]
        print(
            {
                "step": step + 1,
                "positive": rewards.sum(1).int().tolist(),
                "mixed": len(mixed),
                "iterations": results,
            },
            flush=True,
        )
        learned += len(mixed)
    if not learned:
        raise ValueError("No mixed-reward groups. No GRPO updates were performed.")
