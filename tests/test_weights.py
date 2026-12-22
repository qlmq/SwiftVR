"""Reading .safetensors checkpoints without a memory map (swiftvr.weights) and
loading the transformer (from_pretrained). No weights needed; the GPU tests are
skipped without CUDA."""

import json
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


def small_transformer():
    torch.manual_seed(0)
    return tr.WanTransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=16,
        in_channels=4, out_channels=4, text_dim=32, freq_dim=32, ffn_dim=64, num_layers=2,
        rope_max_seq_len=64)


def full_state(model):
    return {**dict(model.named_parameters()), **dict(model.named_buffers())}


class FromPretrainedTest(unittest.TestCase):
    def test_round_trip(self):
        model = small_transformer().eval()
        with tempfile.TemporaryDirectory() as d:
            model.save_pretrained(d)
            config = json.loads((Path(d) / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(config["_class_name"], "WanTransformer3DModel")
            with mock.patch.object(weights, "load_safetensors", wraps=weights.load_safetensors) as spy:
                loaded = tr.WanTransformer3DModel.from_pretrained(d)
            self.assertEqual(spy.call_count, 1)
        self.assertFalse(loaded.training)
        self.assertEqual(list(loaded.config.patch_size), [1, 2, 2])
        self.assertEqual(loaded.config.ffn_dim, 64)
        ref, got = full_state(model), full_state(loaded)
        self.assertEqual(set(got), set(ref))
        for k in ref:
            self.assertTrue(same(got[k], ref[k]), k)
            self.assertEqual(got[k].requires_grad, ref[k].requires_grad, k)
        args = torch.randn(1, 4, 2, 8, 8), torch.ones(1), torch.randn(1, 6, 32)
        self.assertTrue(torch.equal(loaded(*args).sample, model(*args).sample))

    def test_unexpected_tensor(self):
        model = small_transformer()
        with tempfile.TemporaryDirectory() as d:
            model.save_pretrained(d)
            path = Path(d) / "diffusion_pytorch_model.safetensors"
            state = st.load_file(str(path))
            state["blocks.0.attn2.norm_added_q.weight"] = torch.ones(32)  # ignored, as by diffusers
            st.save_file(state, str(path))
            tr.WanTransformer3DModel.from_pretrained(d)
            state["extra"] = torch.ones(2)
            st.save_file(state, str(path))
            with self.assertRaises(RuntimeError):
                tr.WanTransformer3DModel.from_pretrained(d)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_straight_to_the_gpu(self):
        model = small_transformer()
        with tempfile.TemporaryDirectory() as d:
            model.save_pretrained(d)
            # Read into CPU memory, then converted and moved (the old way).
            ref = tr.WanTransformer3DModel.from_pretrained(d).to("cuda", torch.bfloat16)
            got = tr.WanTransformer3DModel.from_pretrained(d, device="cuda", torch_dtype=torch.bfloat16)
        self.assertFalse(got.training)
        self.assert_same_state(got, ref)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_packed_straight_to_the_gpu(self):
        model = small_transformer()
        with tempfile.TemporaryDirectory() as d:
            model.save_pretrained(d)
            # Read into CPU memory, packed, converted and moved (as the pipeline did).
            ref = tr.WanTransformer3DModel.from_pretrained(d)
            ref.fuse_qkv_projections()
            ref = ref.to("cuda", torch.bfloat16)
            got = tr.WanTransformer3DModel.from_pretrained(
                d, device="cuda", torch_dtype=torch.bfloat16, pack_projections=True)
            cpu = tr.WanTransformer3DModel.from_pretrained(d, pack_projections=True)
        self.assertTrue(any(k.endswith("to_qkv.weight") for k, _ in got.named_parameters()))
        self.assert_same_state(got, ref)
        model.fuse_qkv_projections()
        self.assert_same_state(cpu, model)
        # The checkpoint's names are kept for saving.
        self.assertEqual(set(got.state_dict()), set(small_transformer().state_dict()))

    def assert_same_state(self, got, ref):
        ref, got = full_state(ref), full_state(got)
        self.assertEqual(set(got), set(ref))
        for k in ref:
            self.assertEqual(got[k].device, ref[k].device, k)
            self.assertTrue(same(got[k], ref[k]), k)
            self.assertEqual(got[k].requires_grad, ref[k].requires_grad, k)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class LoadIntoTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "t.safetensors"

    def tearDown(self):
        self.tmp.cleanup()

    def test_pieces_and_dtypes(self):
        g = torch.Generator().manual_seed(0)
        tensors = {
            "f32": torch.randn(3, 37, generator=g),
            "f32b": torch.randn(1000, generator=g),
            "bf16": torch.randn(7, generator=g).bfloat16(),
            "f16": torch.randn(2, 3, 5, generator=g).half(),
            "f64": torch.randn(11, generator=g).double(),
            "f8": torch.randn(6, generator=g).to(torch.float8_e4m3fn),
            "i64": torch.arange(-5, 6),
            "scalar": torch.tensor(1.5),
            "empty": torch.empty(0, 4),
            "unused": torch.randn(4, generator=g),
        }
        st.save_file(tensors, str(self.path))
        for dtype in (torch.bfloat16, torch.float32):
            for block, threads in ((64, 1), (100, 3), (1 << 20, 8)):
                with self.subTest(dtype=dtype, block=block, threads=threads):
                    targets = {k: torch.full(v.shape, 7, dtype=dtype if v.is_floating_point() else v.dtype,
                                             device="cuda")
                               for k, v in tensors.items() if k != "unused"}
                    rest = weights.load_safetensors_into(self.path, targets, threads=threads, block=block)
                    self.assertEqual(rest, ["unused"])
                    for k, t in targets.items():
                        self.assertTrue(same(t.cpu(), tensors[k].to(t.dtype)), k)

    def test_errors(self):
        st.save_file({"a": torch.randn(4, 3)}, str(self.path))
        with self.assertRaises(KeyError):
            weights.load_safetensors_into(self.path, {"b": torch.empty(4, 3, device="cuda")})
        with self.assertRaises(ValueError):
            weights.load_safetensors_into(self.path, {"a": torch.empty(3, 4, device="cuda")})
        with self.assertRaises(ValueError):
            weights.load_safetensors_into(self.path, {"a": torch.empty(4, 3)})
        with self.assertRaises(ValueError):
            weights.load_safetensors_into(self.path, {"a": torch.empty(3, 4, device="cuda").t()})


if __name__ == "__main__":
    unittest.main()
