"""Run with python -m unittest discover -s tests (from the repository root, with
the repository on PYTHONPATH). CPU only; no weights or GPU needed (the pipeline
test writes a few small PNG files to a temporary folder)."""

import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from swiftvr.io import padded_4k_plus_1_count
from swiftvr.models.reae import ReAE
from swiftvr.models import transformer as tr
from swiftvr.runner import run_pipeline
from swiftvr.streaming import StreamingTAE, apply_parallel_with_boundary
from swiftvr.streaming.chunk import ChunkSpec, ChunkType, build_chunk_specs


def small_reae():
    torch.manual_seed(0)
    model = ReAE(width_mult=1).eval()
    # Random weights with the default init blow up through the decoder; shrink them.
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(0.5)
    return model


class FrameCountTest(unittest.TestCase):
    def test_padded_count(self):
        self.assertEqual([padded_4k_plus_1_count(n) for n in range(1, 11)],
                         [1, 5, 5, 5, 5, 9, 9, 9, 9, 13])

    def test_specs_cover_padded_frames(self):
        for n in range(1, 120):
            t = padded_4k_plus_1_count(n)
            specs = build_chunk_specs(t, 24)
            self.assertEqual(sum(s.frame_count for s in specs), t)


class BoundedAutoencoderTest(unittest.TestCase):
    """Budgeted encode / decode give the same result as whole chunks."""

    def test_encode_decode_match(self):
        model = small_reae()
        tae = StreamingTAE(model)
        H, W = 64, 96
        torch.manual_seed(1)
        x = torch.rand(1, 28, 3, H, W)
        spec = ChunkSpec(ChunkType.FIRST, 0, 28, 0, 0, True)
        with torch.no_grad():
            tae.reset()
            z_ref, _ = apply_parallel_with_boundary(
                model.encoder, torch.nn.functional.pixel_unshuffle(
                    x.reshape(28, 3, H, W), 2).reshape(1, 28, 12, H // 2, W // 2))
            x_ref, _ = apply_parallel_with_boundary(model.decoder, z_ref)
            ref = tae._postprocess(x_ref)[:, model.frames_to_trim:]

            for budget, step in [(None, 28), (1, 1), (1, 3), (64 << 10, 5), (1 << 20, 4)]:
                with self.subTest(budget=budget, step=step):
                    tae.reset()
                    zs = [tae.encode_frames(x[:, s:s + step], budget) for s in range(0, 28, step)]
                    z = torch.cat([v for v in zs if v is not None], 1)
                    torch.testing.assert_close(z, z_ref, rtol=1e-5, atol=1e-5)
                    tae.reset()
                    out = torch.cat(list(tae.iter_decode_fixed(z_ref, spec, budget)), 1)
                    self.assertEqual(out.shape, ref.shape)
                    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)


class TokenChunkTest(unittest.TestCase):
    """Chunked per-token parts give the same block output."""

    def test_block_chunked_matches(self):
        torch.manual_seed(0)
        dim, heads, T, Hh, Ww = 64, 4, 3, 8, 10
        model = tr.WanTransformer3DModel(
            patch_size=(1, 2, 2), num_attention_heads=heads, attention_head_dim=dim // heads,
            in_channels=4, out_channels=4, text_dim=32, freq_dim=32, ffn_dim=128, num_layers=2,
            rope_max_seq_len=64, self_attn_window_hw=(4, 4)).eval()
        model.prepare_for_inference(attention_backend="sdpa")
        x = torch.randn(1, 4, T, 2 * Hh, 2 * Ww)
        ts = torch.full((1,), 1000.0)
        enc = torch.randn(1, 7, 32)
        with torch.no_grad():
            model.set_token_chunk(None)
            ref = model(x, ts, enc, return_dict=False)[0]
            for chunk in (7, 32, 100):
                with self.subTest(chunk=chunk):
                    model.set_token_chunk(chunk)
                    out = model(x, ts, enc, return_dict=False)[0]
                    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
        model.set_token_chunk(None)


class _FailingTAE:
    """Stands in for StreamingTAE; fails on the first chunk."""

    class model:
        frames_to_trim = 3

    def reset(self):
        pass

    def encode_frames(self, x, budget=None):
        time.sleep(0.5)  # let the reader fill the queues first
        raise RuntimeError("boom")


class _DummyDiT:
    def reset(self):
        pass


class PipelineErrorTest(unittest.TestCase):
    def test_stage_error_does_not_hang(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in"
            src.mkdir()
            for i in range(41):
                Image.fromarray(np.full((8, 8, 3), i, np.uint8)).save(src / f"{i:03d}.png")
            result = {}

            def run():
                try:
                    run_pipeline(
                        video_path=src, final_output_path=str(Path(tmp) / "out.mp4"),
                        png_output_dir=str(Path(tmp) / "png"), tae_stream=_FailingTAE(),
                        dit_stream=_DummyDiT(), prompt_emb=None, device=torch.device("cpu"),
                        dtype=torch.float32, total_frames=41, clip_len=4, lq_h=8, lq_w=8,
                        out_h=8, out_w=8, pad_h=0, pad_w=0, upscale_mode="bilinear",
                        source_fps=30.0, png_save=True, quality=60, queue_size=1, verbose=False)
                except BaseException as e:  # noqa: BLE001
                    result["exc"] = e

            th = threading.Thread(target=run, daemon=True)
            th.start()
            th.join(timeout=20)
            self.assertFalse(th.is_alive(), "run_pipeline hung after a stage error")
            self.assertIsInstance(result.get("exc"), RuntimeError)
            self.assertIn("boom", str(result["exc"]))


if __name__ == "__main__":
    unittest.main()
