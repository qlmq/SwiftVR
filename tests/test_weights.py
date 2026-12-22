"""Reading .safetensors checkpoints without a memory map (swiftvr.weights).
CPU only; no weights needed."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import safetensors.torch as st
import torch

from swiftvr import weights
from swiftvr.models import transformer as tr


def same(a, b):
    return (a.dtype == b.dtype and a.shape == b.shape
            and torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)))


class LoadSafetensorsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def check(self, tensors, threads=8, metadata=None):
        path = self.dir / "t.safetensors"
        st.save_file(tensors, str(path), metadata=metadata)
        got = weights.load_safetensors(path, threads=threads)
        ref = st.load_file(str(path), backend="pread")
        self.assertEqual(set(got), set(ref))
        for k in ref:
            self.assertTrue(same(got[k], ref[k]), k)
        # Each tensor has its own memory, as from safetensors.
        self.assertEqual(len({t.untyped_storage().data_ptr() for t in got.values() if t.numel()}),
                         sum(1 for t in got.values() if t.numel()))
        return got

    def test_dtypes_and_shapes(self):
        g = torch.Generator().manual_seed(0)
        tensors = {
            "f32": torch.randn(3, 5, generator=g),
            "bf16": torch.randn(7, generator=g).bfloat16(),
            "f16": torch.randn(2, 3, 4, generator=g).half(),
            "f64": torch.randn(3, generator=g).double(),
            "i64": torch.arange(-5, 6),
            "i8": torch.arange(-3, 3, dtype=torch.int8),
            "u8": torch.arange(9, dtype=torch.uint8),
            "bool": torch.tensor([True, False, True]),
            "scalar": torch.tensor(1.5),
            "empty": torch.empty(0, 4),
            "f8": torch.randn(6, generator=g).to(torch.float8_e4m3fn),
        }
        self.check(tensors, metadata={"format": "pt"})

    def test_threads(self):
        g = torch.Generator().manual_seed(1)
        tensors = {f"w{i}": torch.randn(1 + i * 37, generator=g) for i in range(40)}
        for threads in (1, 3, 8, 100):
            with self.subTest(threads=threads):
                self.check(tensors, threads=threads)

    def test_truncated_file(self):
        path = self.dir / "t.safetensors"
        st.save_file({"a": torch.randn(1000)}, str(path))
        data = path.read_bytes()
        path.write_bytes(data[:-10])
        with self.assertRaises(ValueError):
            weights.load_safetensors(path)


class DiffusersLoadTest(unittest.TestCase):
    def test_from_pretrained_reads_without_mmap(self):
        torch.manual_seed(0)
        model = tr.WanTransformer3DModel(
            patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=16,
            in_channels=4, out_channels=4, text_dim=32, freq_dim=32, ffn_dim=64, num_layers=2,
            rope_max_seq_len=64)
        original = st.load_file
        with tempfile.TemporaryDirectory() as d:
            model.save_pretrained(d)
            with mock.patch.object(weights, "load_safetensors", wraps=weights.load_safetensors) as spy:
                with weights.safetensors_without_mmap():
                    loaded = tr.WanTransformer3DModel.from_pretrained(d)
            self.assertEqual(spy.call_count, 1)
        self.assertIs(st.load_file, original)
        ref = model.state_dict()
        got = loaded.state_dict()
        self.assertEqual(set(got), set(ref))
        for k in ref:
            self.assertTrue(same(got[k], ref[k]), k)


if __name__ == "__main__":
    unittest.main()
