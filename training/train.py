"""Train Qwen2.5-Coder-3B repair adapters from local, authorized examples."""

import argparse
import importlib
import json
from pathlib import Path


def examples(path, sft):
    rows = []
    seen = set()
    fields = ["problem", "code", "feedback"] + (["target"] if sft else ["id"])
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            row = json.loads(line)
            if not isinstance(row, dict) or any(
                not isinstance(row.get(k), str) or not row[k].strip() for k in fields
            ):
                raise ValueError(f"Line {n}: expected nonempty strings for {fields}")
            key = (row["problem"], row["code"]) if sft else row["id"]
            if key in seen:
                raise ValueError(f"Duplicate training state at line {n}")
            seen.add(key)
            rows.append(row)
    if not rows:
        raise ValueError("Empty dataset")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["sft", "grpo"])
    parser.add_argument(
        "--model",
        required=True,
        type=Path,
        help="Local Qwen2.5-Coder-3B-Instruct directory",
    )
    parser.add_argument("--data", required=True, type=Path, help="Training JSONL")
    parser.add_argument(
        "--out", required=True, type=Path, help="New adapter file (.safetensors)"
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--batch", type=int, help="States per step. Default 32 for SFT, 6 for GRPO"
    )
    parser.add_argument(
        "--gain", default=4, type=float, help="SFT weight for changed tokens"
    )
    parser.add_argument(
        "--ul", default=0.02, type=float, help="SFT unlikelihood coefficient"
    )
    parser.add_argument(
        "--tokens", default=4150, type=int, help="SFT target microbatch token budget"
    )
    parser.add_argument("--parent", type=Path, help="Parent SFT adapter for GRPO")
    parser.add_argument(
        "--judge",
        help="Trusted local GRPO judge client module exposing score(candidates)",
    )
    parser.add_argument(
        "--samples", default=6, type=int, help="Candidates per GRPO state"
    )
    args = parser.parse_args()
    sft = args.stage == "sft"
    if args.batch is None:
        args.batch = 32 if sft else 6
    if args.out.exists() or args.out.suffix != ".safetensors":
        parser.error("Choose a new .safetensors file")
    if (
        args.batch < 1
        or args.samples < 2
        or args.gain < 1
        or args.ul < 0
        or args.tokens < 1
    ):
        parser.error("Invalid training settings")
    if sft and (args.parent or args.judge):
        parser.error("Only GRPO accepts --parent and --judge")
    if not sft and not (args.parent and args.judge):
        parser.error("GRPO requires --parent and --judge")
    if not args.model.is_dir():
        parser.error("Local base model required")
    data = examples(args.data, sft)
    if not sft:
        judge = importlib.import_module(args.judge).score
    from .model import load, restore, save

    tok, net, params = load(str(args.model.resolve()), args.seed)
    if sft:
        from . import supervised

        supervised.run(tok, net, params, data, args)
    else:
        from . import grpo

        restore(args.parent, params)
        grpo.run(tok, net, params, data, args, judge)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, params)


if __name__ == "__main__":
    main()
