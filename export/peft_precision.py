"""Optional inference-only rounding for this project's FP32 LoRA on a BF16 base."""
from contextlib import contextmanager


@contextmanager
def evaluation_precision(model):
    """Round the delta before residual addition as in training.model.Adapt."""
    import peft
    import torch

    if peft.__version__ != "0.18.1" or model.training:
        raise ValueError("Requires PEFT 0.18.1 and model.eval()")
    branches = []
    for name, layer in model.named_modules():
        if not hasattr(layer, "lora_A") or not hasattr(layer, "lora_B"):
            continue
        if (not name.endswith((".self_attn.q_proj", ".self_attn.v_proj"))
                or list(layer.active_adapters) != ["default"] or layer.merged
                or layer.disable_adapters or layer.base_layer.weight.dtype != torch.bfloat16
                or layer.scaling["default"] != 2.0 or layer.r["default"] != 16
                or layer.lora_A["default"].weight.dtype != torch.float32
                or layer.lora_B["default"].weight.dtype != torch.float32):
            raise ValueError(f"Unexpected LoRA structure in {name}")
        branches.append(layer.lora_B["default"])
    if len(branches) != 72:
        raise ValueError("Expected q/v LoRA in all 36 layers")

    # For normal values, scaling by 2 commutes with the BF16 cast.
    def round_delta(module, inputs, value):
        if torch.is_grad_enabled() or value.dtype != torch.float32:
            raise RuntimeError("Use inference_mode with automatic mixed precision off")
        return value.to(torch.bfloat16)

    handles = []
    try:
        for branch in branches:
            handles.append(branch.register_forward_hook(round_delta))
        yield model
    finally:
        for handle in handles:
            handle.remove()
