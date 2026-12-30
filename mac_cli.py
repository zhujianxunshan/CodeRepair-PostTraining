"""Apple Silicon inference using the native LoRA checkpoint. Prints text only."""
import argparse
from pathlib import Path
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from training.model import Adapt, restore
from training import sampling


def load_model(base, checkpoint):
    if not torch.backends.mps.is_available():
        raise RuntimeError("A Mac with Metal and an MPS-enabled PyTorch build is required")
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        base, local_files_only=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        device_map={"": "mps"}, attn_implementation="sdpa"
    )
    model.requires_grad_(False)
    for layer in model.model.layers:
        for key in ("q_proj", "v_proj"):
            setattr(layer.self_attn, key, Adapt(getattr(layer.self_attn, key)))
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    restore(checkpoint, params)
    model.requires_grad_(False).eval()
    sampling.dev = "mps"
    torch.mps.synchronize()
    return tok, model


def generate(tok, model, row, sample=False, seed=95171, budget=768):
    torch.manual_seed(seed)
    start = time.perf_counter()
    with torch.inference_mode():
        item = sampling.generate(tok, model, [row], temp=.75 if sample else 0, budget=budget)[0][0]
    torch.mps.synchronize()
    elapsed = time.perf_counter() - start
    print(f"{item['tokens_out']} tokens, {elapsed:.2f}s, {item['tokens_out']/elapsed:.2f} tokens/s, "
          f"MPS tensors {torch.mps.current_allocated_memory()/1e9:.2f} GB", file=sys.stderr)
    return item


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--problem", type=Path)
    p.add_argument("--code", type=Path)
    p.add_argument("--feedback", type=Path)
    p.add_argument("--sample", action="store_true")
    p.add_argument("--seed", type=int, default=95171)
    p.add_argument("--budget", type=int, default=768)
    args = p.parse_args()
    if not 1 <= args.budget <= 768:
        p.error("Use a budget of 1 to 768 new tokens")
    if args.code and not args.feedback or args.feedback and (args.sample or not args.problem):
        p.error("Repairs need a problem, code and feedback. Sample from a problem alone.")
    row = dict(id="example", kind="repair" if args.code else "rewrite" if args.feedback else "first",
               problem="Read two integers on one line. Print their sum.")
    for name in ("problem", "code", "feedback"):
        if getattr(args, name):
            row[name] = getattr(args, name).read_text(encoding="utf-8")
    if not (args.base / "config.json").is_file():
        p.error("Use --base to specify a local Qwen2.5-Coder-3B-Instruct directory")
    start = time.perf_counter()
    tok, model = load_model(args.base, args.adapter)
    print(f"Load {time.perf_counter()-start:.2f}s", file=sys.stderr)
    result = generate(tok, model, row, args.sample, args.seed, args.budget)
    if result["truncated"]:
        raise RuntimeError("Generation hit the token limit")
    print(result["code"])


if __name__ == "__main__":
    main()
