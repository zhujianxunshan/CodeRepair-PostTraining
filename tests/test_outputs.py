from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from training.output import check_output


class TestOutputs(unittest.TestCase):
    def test_preflight(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as folder:
            target = Path(folder) / "run" / "adapter.safetensors"
            check_output(target, half=True)
            mid = target.with_suffix(".half.safetensors")
            mid.touch()
            check_output(target)
            with self.assertRaises(FileExistsError):
                check_output(target, half=True)
            target.touch()
            with self.assertRaises(FileExistsError):
                check_output(target)
            with self.assertRaises(ValueError):
                check_output(target.with_suffix(".tmp"))
