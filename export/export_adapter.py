"""Offline FP32 LoRA export for this project's Qwen2.5-Coder-3B-Instruct adapters."""
import argparse
import array
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

BASE = "Qwen/Qwen2.5-Coder-3B-Instruct"
CONFIG = dict(base_model_name_or_path=BASE, peft_type="LORA", task_type="CAUSAL_LM",
              inference_mode=True, r=16, lora_alpha=32, lora_dropout=0.0,
              target_modules=["q_proj", "v_proj"], bias="none", fan_in_fan_out=False,
              modules_to_save=None, use_dora=False, use_rslora=False)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def schema():
    for i in range(36):
        for projection, width in (("q_proj", 2048), ("v_proj", 256)):
            stem = f"model.layers.{i}.self_attn.{projection}."
            for role, shape in (("a", [16, 2048]), ("b", [width, 16])):
                yield (stem + role + ".weight",
                       "base_model.model." + stem + "lora_" + role.upper() + ".weight",
                       shape)


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate key in safetensors header")
    return obj


def floats(data):
    values = array.array("f")
    if values.itemsize != 4:
        raise RuntimeError("Requires IEEE binary32 floats")
    values.frombytes(data)
    if sys.byteorder != "little":
        values.byteswap()
    if not all(map(math.isfinite, values)):
        raise ValueError("Nonfinite LoRA parameters")
    return values


def unpack(data, peft=False):
    if len(data) < 8:
        raise ValueError("Missing header")
    n = struct.unpack_from("<Q", data)[0]
    if n > 1000000 or 8 + n + 4 * 3686400 != len(data):
        raise ValueError("Wrong tensor payload size")
    head = json.loads(data[8:8 + n], object_pairs_hook=unique)
    info = head.pop("__metadata__", None)
    if peft and info != {"format": "pt"}:
        raise ValueError("Expected PyTorch safetensors")
    dims = {(p if peft else k): shape for k, p, shape in schema()}
    if set(head) != set(dims):
        raise ValueError("Expected q/v LoRA matrices for 36 layers")
    result = {}
    cursor = 0
    for name in sorted(head, key=lambda k: head[k]["data_offsets"][0]):
        shape = dims[name]
        end = cursor + 4 * math.prod(shape)
        expected = {"shape": shape, "dtype": "F32", "data_offsets": [cursor, end]}
        if head[name] != expected:
            raise ValueError(f"Unexpected tensor metadata for {name}")
        raw = data[8 + n + cursor:8 + n + end]
        floats(raw)
        result[name] = raw
        cursor = end
    return result


def pack(matrices, peft):
    header = {"__metadata__": {"format": "pt"}} if peft else {}
    payload = bytearray()
    for name, target, shape in schema():
        offset = len(payload)
        payload.extend(matrices[name])
        header[target if peft else name] = dict(dtype="F32", shape=shape,
                                               data_offsets=[offset, len(payload)])
    head = json.dumps(header, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)
    return struct.pack("<Q", len(head)) + head + payload


def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2) + "\n").encode()


def convert(source, out, scale=1.0, expected=None, include_native=False):
    """Apply a single FP32 multiplier to B, matching the eval-time mul_ operation."""
    if source.suffix != ".safetensors" or not source.is_file() or source.is_symlink():
        raise ValueError("Expected a regular .safetensors source file")
    if source.stat().st_size > 16000000:
        raise ValueError("Unexpected LoRA size")
    blob = source.read_bytes()
    if expected and sha(blob) != expected:
        raise ValueError("Source SHA-256 mismatch")
    if not math.isfinite(scale):
        raise ValueError("Invalid scale")
    scale = struct.unpack("<f", struct.pack("<f", scale))[0]
    if not math.isfinite(scale):
        raise ValueError("Scale exceeds FP32")
    matrices = unpack(blob)
    if scale != 1.0:
        for key, data in matrices.items():
            if key.endswith(".b.weight"):
                scaled = array.array("f", (v * scale for v in floats(data)))
                if sys.byteorder != "little":
                    scaled.byteswap()
                matrices[key] = scaled.tobytes()
    adapter = pack(matrices, peft=True)
    check = unpack(adapter, peft=True)
    if any(matrices[k] != check[p] for k, p, _ in schema()):
        raise ValueError("PEFT round-trip failed")
    files = {"adapter_model.safetensors": adapter, "adapter_config.json": encode(CONFIG)}
    if include_native:
        native = blob if scale == 1.0 else pack(matrices, peft=False)
        if unpack(native) != matrices:
            raise ValueError("Native round-trip failed")
        files["native.safetensors"] = native
    manifest = dict(base_model=BASE, source_sha256=sha(blob), b_scale_fp32=scale,
                    tensors=len(matrices), parameters=sum(map(len, matrices.values())) // 4,
                    sha256={k: sha(data) for k, data in files.items()})
    files["conversion.json"] = encode(manifest)
    files["SHA256SUMS"] = "".join(f"{sha(v)}  {k}\n" for k, v in sorted(files.items())).encode()
    out.mkdir(mode=0o700)
    for name, payload in files.items():
        dest = out / name
        with dest.open("xb") as f:
            f.write(payload)
        if dest.read_bytes() != payload:
            raise OSError(f"Write verification failed for {name}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="New directory")
    parser.add_argument("--scale", type=float, default=1.0,
                        help="Multiply B once in FP32, e.g. --scale 0.5")
    parser.add_argument("--sha256", help="Expected original checkpoint SHA-256")
    parser.add_argument("--include-native", action="store_true",
                        help="Also export native.safetensors with scaling already applied")
    args = parser.parse_args()
    print(encode(convert(args.source, args.output, args.scale,
                         args.sha256, args.include_native)).decode(), end="")


if __name__ == "__main__":
    main()
