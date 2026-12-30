"""Check all adapter destinations before allocating a model."""
from pathlib import Path


def check_output(path, *, half=False):
    path = Path(path)
    if path.suffix != ".safetensors":
        raise ValueError("Use a .safetensors destination")
    paths = [path]
    if half:
        paths.append(path.with_suffix(".half.safetensors"))
    for candidate in paths:
        if candidate.exists() or candidate.is_symlink():
            raise FileExistsError(f"Refusing to overwrite {candidate}")
    path.parent.mkdir(parents=True, exist_ok=True)
