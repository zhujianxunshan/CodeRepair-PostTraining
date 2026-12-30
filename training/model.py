"""Rank-16 adapters and tokenization for Qwen2.5-Coder-3B-Instruct."""

import torch
from pathlib import Path
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer


class Adapt(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.a = nn.Linear(
            layer.in_features, 16, bias=False, device=layer.weight.device
        )
        self.b = nn.Linear(
            16, layer.out_features, bias=False, device=layer.weight.device
        )
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.layer(x) + (2 * self.b(self.a(x.float()))).to(x.dtype)


def load(md, seed, adapter=True):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training")
    torch.manual_seed(seed)
    torch.set_num_threads(1)

    tok = AutoTokenizer.from_pretrained(md, local_files_only=True, padding_side="left")
    net = AutoModelForCausalLM.from_pretrained(
        md,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    ).eval()
    net.requires_grad_(False)
    if adapter:
        for block in net.model.layers:
            for k in ["q_proj", "v_proj"]:
                setattr(block.self_attn, k, Adapt(getattr(block.self_attn, k)))
    return tok, net, {k: p for k, p in net.named_parameters() if p.requires_grad}


def save(path, params):
    state = {k: v.detach().cpu() for k, v in params.items()}
    if not all(torch.isfinite(v).all() for v in state.values()):
        raise FloatingPointError("Invalid adapter values")
    # Reserve the name exclusively, even if a competing run started after preflight.
    Path(path).touch(exist_ok=False)
    save_file(state, str(path))
    saved = load_file(str(path))
    if not all(torch.equal(t, saved[k]) for k, t in state.items()):
        raise OSError("Adapter readback failed")


def restore(path, params):
    state = load_file(str(path))
    if state.keys() != params.keys():
        raise ValueError("Mismatched adapter keys")
    with torch.no_grad():
        for k, v in params.items():
            if v.shape != state[k].shape or not torch.isfinite(state[k]).all():
                raise ValueError(k)
            v.copy_(state[k])


def repair_message(row):
    instruction = (
        "Fix the incorrect Python 3 program. It must work for all valid inputs. "
        "Read standard input and write standard output. Use only the standard library. "
        "Return a complete corrected program in a single Python code block without commentary."
    )
    body = (
        row["problem"]
        + "\n\nFailed submission\n```python\n"
        + row["code"]
        + "\n```\n\nExecution feedback\n"
        + row["feedback"]
    )
    return instruction + "\n\n" + body


def template(tok, row):
    kind = row.get("kind", "repair")
    if kind == "first":
        text = (
            "Solve the following programming problem. Write a complete Python 3 program "
            "that reads standard input and writes standard output. Use only the standard "
            "library. Return a single Python code block without commentary.\n\n"
            + row["problem"]
        )
    elif kind == "rewrite":
        text = (
            "Solve the programming problem again from scratch. The previous attempt was "
            "incorrect. Check the input format, algorithm and all edge cases before "
            "responding. Write only the complete Python 3 program in one code block, "
            "using standard input and output. Use only the standard library.\n\n"
            + row["problem"] + "\n\nExecution feedback from the previous attempt\n"
            + row["feedback"]
        )
    elif kind == "repair":
        text = repair_message(row)
    else:
        raise ValueError(kind)
    messages = [{"role": "user", "content": text}]
    return (
        tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        + "```python\n"
    )
