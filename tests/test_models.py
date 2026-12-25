"""The parts of the models, tiny and with random weights: the ways to run and to load them give
the same result (with INT8 layers: nearly). No checkpoint needed; what needs CUDA or Triton is
skipped without it. Added in this fork (2026-12-25), from the tests of each part.

Run with python -m unittest discover -s tests (from the repository root, with the repository on
PYTHONPATH).
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import safetensors.torch as st
import torch
import torch.nn.functional as F

from swiftvr import weights
from swiftvr.io import padded_4k_plus_1_count
from swiftvr.models.offload import spread_indices
from swiftvr.models.reae import ReAE
from swiftvr.models.transformer import WanRotaryPosEmbed, WanTransformer3DModel
from swiftvr.pipeline import SwiftVRPipeline
from swiftvr.streaming import StreamingTAE, apply_parallel_with_boundary, dit
from swiftvr.streaming.chunk import ChunkSpec, ChunkType, build_chunk_specs

CUDA = torch.cuda.is_available()
TRITON = importlib.util.find_spec("triton") is not None


def small_transformer():
    torch.manual_seed(0)
    return WanTransformer3DModel(  # INT8 layers need sizes in multiples of 128
        patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=64, in_channels=4,
        out_channels=4, text_dim=32, freq_dim=32, ffn_dim=256, num_layers=6, rope_max_seq_len=64,
        self_attn_window_hw=(4, 4)).eval()


def model_inputs(device="cpu", dtype=torch.float32):
    """Latents (240 tokens), the timestep, a prompt."""
    g = torch.Generator().manual_seed(1)
    return (torch.randn(1, 4, 3, 16, 20, generator=g).to(device, dtype),
            torch.full((1,), 1000.0, device=device),
            torch.randn(1, 7, 32, generator=g).to(device, dtype))


def same(a, b):
    return (a.dtype == b.dtype and a.shape == b.shape
            and torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)))


class RunningTest(unittest.TestCase):
    def test_clips_have_every_frame(self):
        for frames in range(1, 120):
            padded = padded_4k_plus_1_count(frames)
            self.assertIn(padded - frames, range(4))
            self.assertEqual(padded % 4, 1)
            self.assertEqual(sum(s.frame_count for s in build_chunk_specs(padded, 24)), padded)

    def test_autoencoder_in_parts(self):
        """Within a memory budget, in any number of frames at a time, and with the fused
        upsampling, against each clip whole."""
        torch.manual_seed(0)
        model = ReAE(width_mult=1).eval()
        with torch.no_grad():
            for p in model.parameters():
                p.mul_(0.5)  # random weights would blow up through the decoder
        model.load_state_dict(model.state_dict())  # makes the fused weights
        tae, frames = StreamingTAE(model), 16
        x = torch.rand(1, frames, 3, 64, 96)
        spec = ChunkSpec(ChunkType.FIRST, 0, frames, 0, 0, True)
        with torch.no_grad():
            z_ref, _ = apply_parallel_with_boundary(
                model.encoder, F.pixel_unshuffle(x[0], 2).unsqueeze(0))
            whole, _ = apply_parallel_with_boundary(model.decoder, z_ref)
            ref = tae._postprocess(whole)[:, model.frames_to_trim:]
            for budget, step, fused in ((None, frames, False), (1, 3, False), (64 << 10, 5, True)):
                with self.subTest(budget=budget, step=step, fused=fused):
                    model.set_decoder_fusion(fused)
                    tae.reset()
                    z = [tae.encode_frames(x[:, s:s + step], budget) for s in range(0, frames, step)]
                    z = torch.cat([part for part in z if part is not None], 1)
                    torch.testing.assert_close(z, z_ref, rtol=1e-5, atol=1e-5)
                    out = torch.cat(list(tae.iter_decode_fixed(z_ref, spec, budget)), 1)
                    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

    def test_dit_in_parts(self):
        """The streaming forward, also with a few tokens at a time, against the model's own."""
        model = small_transformer()
        model.prepare_for_inference(attention_backend="sdpa")
        x, timestep, prompt = model_inputs()
        ref = model(x, timestep, prompt).sample
        condition = dit._precompute_cond(model, 1, prompt[0], timestep)
        # Past the end of the position table (a video of over 4096 frames) it is made longer.
        long = WanRotaryPosEmbed(64, (1, 2, 2), 600)
        for got, wanted in zip(*(dit._rope_with_offset(rope, 3, 8, 10, t_off=150) for rope in (
                WanRotaryPosEmbed(64, (1, 2, 2), 64), long))):
            torch.testing.assert_close(got, wanted, rtol=0, atol=1e-5)
        for chunk in (None, 7, 100):
            with self.subTest(chunk=chunk):
                model.set_token_chunk(chunk)
                out = dit._dit_forward_chunk(model, x, *condition)
                torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)

    @unittest.skipUnless(CUDA, "needs CUDA")
    def test_blocks_in_cpu_memory(self):
        self.assertEqual(spread_indices(10, 30), list(range(1, 30, 3)))
        model = small_transformer()
        model.prepare_for_inference(attention_backend="sdpa")
        model.to("cuda")
        inputs = model_inputs("cuda")
        ref = model(*inputs).sample
        state = {k: v.clone() for k, v in model.state_dict().items()}
        # 3 of 6: one buffer; 4: neighbours, so two; 0: back on the GPU.
        for count in (3, 4, 0):
            with self.subTest(count=count):
                model.set_block_offload(count)
                self.assertEqual(model.block_offload, count)
                for _ in range(2):  # the prefetch goes round
                    self.assertTrue(torch.equal(model(*inputs).sample, ref))
                if count:  # after a run that ended early: another block is loaded than the first
                    with torch.inference_mode():
                        model._block_offloader._after(model._block_offloader.order[0])
                    self.assertTrue(torch.equal(model(*inputs).sample, ref))
        places = [p.data_ptr() for p in model.parameters()]
        self.assertEqual(len(places), len(set(places)))  # no shared buffers left
        for k, v in model.state_dict().items():
            self.assertTrue(v.is_cuda and torch.equal(v, state[k]), k)

    @unittest.skipUnless(CUDA and TRITON, "needs CUDA and Triton")
    def test_int8(self):
        model = small_transformer()
        with torch.no_grad():
            for block in model.blocks:  # so that the scales and shifts of the norms matter
                block.scale_shift_table.normal_()
        pipe = SwiftVRPipeline(ReAE(), model, torch.zeros(7, 32))
        pipe.to("cuda", "bfloat16", attention_backend="sdpa")
        inputs = model_inputs("cuda", torch.bfloat16)

        def difference(a, b):
            return ((a.float() - b.float()).norm() / b.float().norm()).item()

        ref = model(*inputs).sample
        model.set_block_offload(2)
        with self.assertRaises(ValueError):
            pipe.set_dit_linear("int8")
        model.set_block_offload(0)
        pipe.set_dit_linear("int8")
        out = model(*inputs).sample
        self.assertTrue(0 < difference(out, ref) < 0.05)
        model.set_token_chunk(16)
        self.assertLess(difference(model(*inputs).sample, out), 0.01)
        pipe.to("cuda", "bfloat16")  # nothing to do: the scales stay in float32
        self.assertEqual(model.blocks[0].attn1.to_qkv.weight_scale.dtype, torch.float32)
        for impossible in (lambda: pipe.to(dtype="float16"), lambda: pipe.set_dit_linear("bf16"),
                           lambda: model.set_block_offload(2)):
            with self.assertRaises(ValueError):
                impossible()


class LoadingTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.path = self.folder / "t.safetensors"

    def save_tensors(self):
        g = torch.Generator().manual_seed(0)
        tensors = {
            "f32": torch.randn(3, 37, generator=g), "f32b": torch.randn(1000, generator=g),
            "f16": torch.randn(2, 3, 5, generator=g).half(), "f64": torch.randn(11, generator=g).double(),
            "bf16": torch.randn(7, generator=g).bfloat16(),
            "f8": torch.randn(6, generator=g).to(torch.float8_e4m3fn),
            "i64": torch.arange(-5, 6), "u8": torch.arange(9, dtype=torch.uint8),
            "bool": torch.tensor([True, False, True]), "scalar": torch.tensor(1.5), "empty": torch.empty(0, 4)}
        st.save_file(tensors, str(self.path), metadata={"format": "pt"})
        return tensors

    def test_file_into_cpu_memory(self):
        tensors = self.save_tensors()
        for threads in (1, 8):
            got = weights.load_safetensors(self.path, threads=threads)
            self.assertEqual(set(got), set(tensors))
            for k, v in tensors.items():
                self.assertTrue(same(got[k], v), k)
        self.path.write_bytes(self.path.read_bytes()[:-10])
        with self.assertRaises(ValueError):
            weights.load_safetensors(self.path)

    @unittest.skipUnless(CUDA, "needs CUDA")
    def test_file_into_gpu_memory(self):
        tensors = self.save_tensors()
        for dtype, block, threads in ((torch.bfloat16, 64, 1), (torch.float32, 100, 3), (torch.bfloat16, 1 << 20, 8)):
            with self.subTest(dtype=dtype, block=block):
                targets = {k: torch.empty(v.shape, dtype=dtype if v.is_floating_point() else v.dtype, device="cuda")
                           for k, v in tensors.items() if k != "f64"}
                rest = weights.load_safetensors_into(self.path, targets, threads=threads, block=block)
                self.assertEqual(rest, ["f64"])
                for k, v in targets.items():
                    self.assertTrue(same(v.cpu(), tensors[k].to(v.dtype)), k)
        for name, target, error in (("none", torch.empty(4, device="cuda"), KeyError),
                                    ("f32", torch.empty(37, 3, device="cuda"), ValueError),
                                    ("f32", torch.empty(37, 3, device="cuda").t(), ValueError),
                                    ("f32", torch.empty(3, 37), ValueError)):
            with self.assertRaises(error):
                weights.load_safetensors_into(self.path, {name: target})

    def test_transformer(self):
        """Loaded with packed projections: the weights, the names and the output stay."""
        model, inputs = small_transformer(), model_inputs()
        ref = model(*inputs).sample
        model.save_pretrained(self.folder)
        path = self.folder / model.weights_name
        state = st.load_file(str(path))
        ignored = {"blocks.0.attn2.norm_added_q.weight": torch.ones(2)}  # as by diffusers
        st.save_file({**state, **ignored}, str(path))

        for device, dtype in (("cpu", torch.float32), *([("cuda", torch.bfloat16)] if CUDA else [])):
            with self.subTest(device=device):
                got = WanTransformer3DModel.from_pretrained(
                    self.folder, device=device, torch_dtype=dtype, pack_projections=True)
                self.assertTrue(got.blocks[0].attn1.fused_projections)
                self.assertFalse(got.training)
                self.assertEqual(set(got.state_dict()), set(state))
                for k, v in got.state_dict().items():
                    self.assertTrue(v.device.type == device and same(v.cpu(), state[k].to(dtype)), k)
                if device == "cpu":
                    torch.testing.assert_close(got(*inputs).sample, ref)
                    got.unfuse_qkv_projections()
                    torch.testing.assert_close(got(*inputs).sample, ref)
                else:  # against the model moved there
                    model.to(device, dtype)
                    there = model_inputs(device, dtype)
                    torch.testing.assert_close(got(*there).sample, model(*there).sample, rtol=0.02, atol=0.02)

        st.save_file({**state, "extra": torch.ones(2)}, str(path))
        with self.assertRaises(RuntimeError):
            WanTransformer3DModel.from_pretrained(self.folder)


if __name__ == "__main__":
    unittest.main()
