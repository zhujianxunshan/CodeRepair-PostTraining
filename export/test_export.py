"""Standard-library-only tests using synthetic project-shaped tensors."""
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

import export_adapter as e


class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        cls.root = Path(cls.temp.name)
        cls.source = cls.root / "fixture.safetensors"
        cls.data = {k: struct.pack("<f", i / 16) * math.prod(shape)
                    for i, (k, _, shape) in enumerate(e.schema(), 1)}
        cls.source.write_bytes(e.pack(cls.data, peft=False))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_unscaled(self):
        out = self.root / "raw"
        meta = e.convert(self.source, out, include_native=True)
        self.assertEqual(meta["parameters"], 3686400)
        self.assertEqual(meta["tensors"], 144)
        self.assertEqual(self.source.read_bytes(), (out / "native.safetensors").read_bytes())
        config = json.loads((out / "adapter_config.json").read_text())
        self.assertEqual(config["lora_alpha"] / config["r"], 2)
        self.assertEqual(config["target_modules"], ["q_proj", "v_proj"])
        self.assertEqual(meta, json.loads((out / "conversion.json").read_text()))
        for line in (out / "SHA256SUMS").read_text().splitlines():
            hexdigest, filename = line.split("  ")
            self.assertEqual(e.sha((out / filename).read_bytes()), hexdigest)

    def test_scaled(self):
        out = self.root / "scaled"
        factor = 0.7
        fp32_factor = struct.unpack("<f", struct.pack("<f", factor))[0]
        meta = e.convert(self.source, out, scale=factor, include_native=True)
        self.assertEqual(meta["b_scale_fp32"], fp32_factor)
        peft = e.unpack((out / "adapter_model.safetensors").read_bytes(), peft=True)
        native = e.unpack((out / "native.safetensors").read_bytes())
        for i, (k, p, shape) in enumerate(e.schema(), 1):
            weight = i / 16 * (fp32_factor if k.endswith(".b.weight") else 1)
            self.assertEqual(peft[p], struct.pack("<f", weight) * math.prod(shape))
            self.assertEqual(peft[p], native[k])

    def test_rejects_invalid_payloads(self):
        blob = self.source.read_bytes()
        for bad in [blob[:-1], blob + b"X", blob.replace(b"F32", b"F16", 1),
                    blob[:-4] + struct.pack("<f", float("nan")),
                    blob.replace(b"q_proj.a", b"q_proj.b", 1)]:
            with self.assertRaises(ValueError):
                e.unpack(bad)

    def test_rejects_invalid_inputs(self):
        for options in ({"scale": float("inf")}, {"expected": "0" * 64}):
            with self.assertRaises(ValueError):
                e.convert(self.source, self.root / "invalid", **options)
        self.assertFalse((self.root / "invalid").exists())

    def test_refuses_overwrite(self):
        with self.assertRaises(FileExistsError):
            e.convert(self.source, self.root)


if __name__ == "__main__":
    unittest.main()
