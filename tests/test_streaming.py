"""Run with python -m unittest discover -s tests (from the repository root, with
the repository on PYTHONPATH). CPU only; no weights or GPU needed (the pipeline
tests write a few small PNG files and videos to a temporary folder)."""

import _thread
import tempfile
import threading
import time
import unittest
from fractions import Fraction
from pathlib import Path

import av

import numpy as np
import torch
from PIL import Image

from swiftvr.encoding import VideoEncoder
from swiftvr.io import padded_4k_plus_1_count
from swiftvr.media import probe_input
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
                        source_fps=30.0, png_save=True, queue_size=1, verbose=False)
                except BaseException as e:  # noqa: BLE001
                    result["exc"] = e

            th = threading.Thread(target=run, daemon=True)
            th.start()
            th.join(timeout=20)
            self.assertFalse(th.is_alive(), "run_pipeline hung after a stage error")
            self.assertIsInstance(result.get("exc"), RuntimeError)
            self.assertIn("boom", str(result["exc"]))


class _PassTAE:
    """Stands in for StreamingTAE: a latent holds 4 frames as its channels, and decoding
    gives them back (the first decode without the first frames_to_trim), so that the
    frame counts work out as with the model."""

    class model:
        frames_to_trim = 3

    def reset(self):
        self.pending = []

    def encode_frames(self, x, budget=None):
        self.pending.extend(x[0].unbind(0))
        count = len(self.pending) // 4
        if not count:
            return None
        latents = [torch.cat(self.pending[4 * i:4 * i + 4], 0) for i in range(count)]
        self.pending = self.pending[4 * count:]
        return torch.stack(latents, 0).unsqueeze(0)

    def iter_decode_fixed(self, z, spec, budget=None):
        frames = z[0].reshape(z.shape[1] * 4, 3, *z.shape[-2:])
        if spec.is_first_decode:
            frames = frames[self.model.frames_to_trim:]
        yield frames.unsqueeze(0)


class _PassDiT:
    def reset(self):
        pass

    def denoise(self, z, prompt_emb):
        return z

    def denoise_last_chunk(self, z, spec, prompt_emb, prev, n_lat, device, dtype):
        return z


def _make_video(path, frames, width=64, height=48, rate=Fraction(24000, 1001)):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=rate)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        for i in range(frames):
            rgb = np.zeros((height, width, 3), np.uint8)
            rgb[:, :, 0] = 8 * i % 256
            rgb[:, : width // 2, 1] = 200
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))


def _video_facts(path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        frames = sum(1 for _ in container.decode(stream))
        return (frames, stream.codec_context.width, stream.codec_context.height,
                stream.average_rate, stream.codec_context.pix_fmt, stream.codec_context.name)


class VideoOutputTest(unittest.TestCase):
    """The writer stage: an encoder of encoding.py into a temporary file that becomes the
    output, every input frame, the clips reported."""

    def run_pipeline(self, src, out, encoder, frames, on_clip=None, on_temporary=None):
        info = probe_input(src)
        return run_pipeline(
            video_path=src, final_output_path=str(out), png_output_dir=str(out.parent),
            tae_stream=_PassTAE(), dit_stream=_PassDiT(), prompt_emb=None,
            device=torch.device("cpu"), dtype=torch.float32,
            total_frames=padded_4k_plus_1_count(frames), clip_len=8,
            lq_h=info.height, lq_w=info.width, out_h=info.height, out_w=info.width,
            pad_h=0, pad_w=0, upscale_mode="bilinear", source_fps=info.fps, png_save=False,
            encoder=encoder, queue_size=1, verbose=False, source_frames=info.frames,
            on_clip=on_clip, on_temporary=on_temporary)

    def test_video_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.mkv"
            _make_video(src, 30)
            info = probe_input(src)
            self.assertEqual((info.frames, info.width, info.height, info.fps),
                             (30, 64, 48, Fraction(24000, 1001)))
            for codec, pix_fmt, suffix in (("libx265", "yuv420p", ".mp4"),
                                           ("ffv1", "yuv420p10le", ".mkv"),
                                           ("libx264", "yuv444p", ".mkv")):
                with self.subTest(codec=codec, pix_fmt=pix_fmt):
                    out = Path(tmp) / f"out-{codec}{suffix}"
                    clips, temporaries = [], []
                    encoder = VideoEncoder(codec, pixel_format=None if codec == "libx265" else pix_fmt)
                    written, _ = self.run_pipeline(
                        src, out, encoder, 30,
                        on_clip=lambda *a: clips.append(a), on_temporary=temporaries.append)
                    self.assertEqual(written, 30)
                    self.assertEqual(_video_facts(out),
                                     (30, 64, 48, Fraction(24000, 1001), pix_fmt,
                                      {"libx265": "hevc", "libx264": "h264"}.get(codec, codec)))
                    self.assertEqual([c[0] for c in clips], list(range(len(clips))))
                    self.assertEqual(sum(c[1] for c in clips), 30)
                    self.assertEqual(clips[-1][2], 30)
                    self.assertEqual(len(temporaries), 1)
                    self.assertFalse(temporaries[0].exists())
                    self.assertEqual(temporaries[0].parent, out.parent)

    def test_cancel_removes_the_temporary_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.mkv"
            _make_video(src, 40)
            out = Path(tmp) / "out.mkv"
            temporaries = []

            def cancel(index, *_):
                if index == 1:
                    _thread.interrupt_main()  # what "cancel" on stdin does
                    time.sleep(1)

            with self.assertRaises(KeyboardInterrupt):
                self.run_pipeline(src, out, VideoEncoder("ffv1"), 40, on_clip=cancel,
                                  on_temporary=temporaries.append)
            self.assertFalse(out.exists())
            self.assertEqual(len(temporaries), 1)
            self.assertFalse(temporaries[0].exists())


if __name__ == "__main__":
    unittest.main()
