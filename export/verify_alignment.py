"""Compare native and PEFT LoRA on synthetic prompts with local files only."""
import argparse
import json
import os
import sys
from pathlib import Path

from export_adapter import convert, schema, sha
from peft_precision import evaluation_precision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original unscaled native checkpoint")
    parser.add_argument("output", type=Path, help="New export directory")
    parser.add_argument("--base", type=Path, default=Path("base"))
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--sha256", help="Expected SHA-256 of original native checkpoint")
    parser.add_argument("--report", type=Path, help="New .json report path")
    parser.add_argument("--peft-lib", type=Path, help="Local directory containing peft/")
    args = parser.parse_args()
    if args.peft_lib:
        sys.path.insert(0, str(args.peft_lib.resolve()))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import peft
    import transformers
    import safetensors
    from training.model import load, restore, template, Adapt

    converted = convert(args.source, args.output, args.scale, args.sha256, include_native=True)
    tok, net, params = load(str(args.base.resolve()), seed=17)
    restore(args.source, params)
    with torch.no_grad():
        for name, value in params.items():
            if name.endswith(".b.weight"):
                value.mul_(args.scale)
    expected = {key: param.detach().cpu() for key, param in params.items()}
    saved = safetensors.torch.load_file(str(args.output / "native.safetensors"))
    if set(saved) != set(expected) or not all(torch.equal(v, saved[k]) for k, v in expected.items()):
        raise ValueError("Native FP32 parameters differ after export")
    net.eval()
    problem = "Read integers x and y and print 3*x + 2*y."
    failure = dict(problem=problem, code="x, y = map(int, input().split())\nprint(x+y)",
                   feedback="Input: 2 3\nExpected: 12\nActual: 5")
    rows = [dict(problem=problem, kind="first"), dict(failure, kind="repair"),
            dict(failure, kind="rewrite")]
    encoded = tok([template(tok, r) for r in rows], padding=True, add_special_tokens=False,
                  return_tensors="pt").to("cuda:0")
    mask = encoded.attention_mask.bool()

    @torch.inference_mode()
    def logits(model):
        output = model(**encoded, use_cache=False).logits[mask].float()
        if not torch.isfinite(output).all():
            raise ValueError("Nonfinite logits")
        return output

    def compare(first, second):
        return dict(max_abs=(first - second).abs().max().item(),
                    argmax_matching=(first.argmax(-1) == second.argmax(-1)).sum().item(),
                    positions=first.size(0), equal=torch.equal(first, second))

    native = logits(net)
    for block in net.model.layers:
        for attr in ("q_proj", "v_proj"):
            layer = getattr(block.self_attn, attr)
            if not isinstance(layer, Adapt):
                raise ValueError("Unexpected native module")
            setattr(block.self_attn, attr, layer.layer)
    reference = logits(net)
    model = peft.PeftModel.from_pretrained(
        net, str(args.output.resolve()), is_trainable=False,
        local_files_only=True, autocast_adapter_dtype=True,
    ).eval()
    loaded = peft.get_peft_model_state_dict(model, save_embedding_layers=False)
    if len(loaded) != len(expected):
        raise ValueError("PEFT parameter count mismatch")
    for name, target, _ in schema():
        if loaded[target].dtype != torch.float32 or not torch.equal(loaded[target].cpu(), expected[name]):
            raise ValueError(f"PEFT parameter mismatch for {target}")
    standard = logits(model)
    with evaluation_precision(model):
        aligned = logits(model)
    restored = torch.equal(standard, logits(model))
    with model.disable_adapter():
        disabled = torch.equal(reference, logits(model))
    report = dict(weights=converted, versions=dict(torch=torch.__version__,
                  transformers=transformers.__version__, peft=peft.__version__,
                  safetensors=safetensors.__version__),
                  base_config_sha256=sha((args.base / "config.json").read_bytes()),
                  hardware=torch.cuda.get_device_name(0), native_parameters_equal=True,
                  peft_parameters_equal=True, standard_restored=restored,
                  disabled_matches_base=disabled, prompts=[r["kind"] for r in rows],
                  peft_vs_native=compare(standard, native),
                  aligned_vs_native=compare(aligned, native),
                  adapted_vs_base=compare(native, reference))
    data = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    print(data, flush=True)
    if args.report:
        with args.report.open("x", encoding="utf-8") as dst:
            print(data, file=dst)
    if not restored or not disabled or not report["aligned_vs_native"]["equal"]:
        raise RuntimeError("Logits check failed, inspect the report")


if __name__ == "__main__":
    main()
