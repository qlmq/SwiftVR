"""The speed-ups that change the output slightly: --decoder-fusion (CPU) and
--dit-linear int8 (needs CUDA and Triton; skipped without them). No weights needed."""

import contextlib
import importlib.util
import io
import unittest
from pathlib import Path
from unittest import mock

import torch

from swiftvr.models import reae
from swiftvr.models import transformer as tr

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "inference.py"
_TRITON = importlib.util.find_spec("triton") is not None


class DecoderFusionTest(unittest.TestCase):
    def test_same_as_the_original_in_float32(self):
        torch.manual_seed(0)
        for stride in (2, 3):
            with self.subTest(stride=stride):
                layer = reae.TGrow(8, stride)
                x = torch.randn(5, 8, 6, 7)
                with torch.no_grad():
                    ref = layer(x)
                    layer.fused = True
                    out = layer(x)
                self.assertEqual(out.shape, ref.shape)
                torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)

    def test_weights_made_when_loaded(self):
        layer = reae.TGrow(4, 2)
        layer.load_state_dict({"conv3d.weight": torch.randn(4, 4, 3, 1, 1)})
        k = layer.conv3d.weight[:, :, :, 0, 0]
        expected = torch.cat([k[:, :, 1] + k[:, :, 2], k[:, :, 0] + k[:, :, 1]])[:, :, None, None]
        self.assertTrue(torch.equal(layer.fused_weight, expected))
        self.assertNotIn("fused_weight", layer.state_dict())  # the checkpoints stay as they are
        layer.to(torch.bfloat16)  # summed in float32, rounded once
        self.assertTrue(torch.equal(layer.fused_weight, expected.bfloat16()))

    def test_switch(self):
        model = reae.ReAE()
        grows = [m for m in model.decoder.modules() if isinstance(m, reae.TGrow)]
        self.assertEqual([m.stride for m in grows], [1, 2, 2])
        model.set_decoder_fusion(True)
        self.assertEqual([m.fused for m in grows], [False, True, True])
        model.set_decoder_fusion(False)
        self.assertFalse(any(m.fused for m in grows))


@unittest.skipUnless(torch.cuda.is_available() and _TRITON, "needs CUDA and Triton")
class Int8LinearTest(unittest.TestCase):
    def setUp(self):
        # The INT8 layers need sizes in multiples of 128.
        torch.manual_seed(0)
        self.model = tr.WanTransformer3DModel(
            patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=64,
            in_channels=4, out_channels=4, text_dim=32, freq_dim=32, ffn_dim=256, num_layers=4,
            rope_max_seq_len=64, self_attn_window_hw=(4, 4)).eval()
        self.model.prepare_for_inference(attention_backend="sdpa")
        self.model.to("cuda", torch.bfloat16)
        g = torch.Generator().manual_seed(1)
        self.x = torch.randn(1, 4, 3, 16, 20, generator=g).cuda().bfloat16()
        self.ts = torch.full((1,), 1000.0, device="cuda")
        self.enc = torch.randn(1, 7, 32, generator=g).cuda().bfloat16()

    def tearDown(self):
        self.model.set_block_offload(0)

    def run_model(self):
        with torch.inference_mode():
            return self.model(self.x, self.ts, self.enc, return_dict=False)[0].float()

    def test_close_to_bf16(self):
        ref = self.run_model()
        self.model.set_linear_int8()
        self.assertTrue(self.model.linear_int8)
        out = self.run_model()
        error = ((out - ref).norm() / ref.norm()).item()
        self.assertLess(error, 0.05)
        self.assertGreater(error, 0)  # it did change
        # The same again with the token chunks (the norms fused into quantizing).
        self.model.set_token_chunk(16)
        try:
            chunked = self.run_model()
        finally:
            self.model.set_token_chunk(None)
        self.assertLess(((chunked - out).norm() / out.norm()).item(), 0.01)

    def test_fused_norm_as_separate_steps(self):
        from swiftvr.kernels.int8_linear import quantize

        block = self.model.blocks[0]
        g = torch.Generator(device="cuda").manual_seed(2)
        h = (torch.randn(1, 300, 128, device="cuda", generator=g) * 2 + 0.5).bfloat16()
        scale = (0.1 * torch.randn(1, 1, 128, device="cuda", generator=g)).bfloat16()
        shift = (0.1 * torch.randn(1, 1, 128, device="cuda", generator=g)).bfloat16()
        block.int8_linear = True
        try:
            fused = block._modulated(block.norm1, h, scale, shift)
        finally:
            block.int8_linear = False
        x = torch.nn.functional.layer_norm(h.float(), (128,), eps=block.norm1.eps)
        separate = quantize(x * (1 + scale.float()) + shift.float())
        self.assertEqual(fused.shape, h.shape)
        self.assertLessEqual((fused.values.int() - separate.values.int()).abs().max().item(), 1)
        torch.testing.assert_close(fused.scales, separate.scales, rtol=1e-5, atol=0)

    def test_pipeline_keeps_the_scales(self):
        from swiftvr.pipeline import SwiftVRPipeline

        pipe = SwiftVRPipeline(reae.ReAE(), self.model, torch.zeros(7, 32))
        pipe.to("cuda", "bfloat16", attention_backend="sdpa")
        pipe.set_dit_linear("int8")
        layer = self.model.blocks[0].attn1.to_qkv
        pipe.to("cuda", "bfloat16")  # nothing to do
        self.assertEqual(layer.weight_scale.dtype, torch.float32)
        with self.assertRaises(ValueError):
            pipe.to(dtype="float16")
        with self.assertRaises(ValueError):
            pipe.set_dit_linear("bf16")

    def test_not_with_offloaded_blocks(self):
        self.model.set_block_offload(2)
        with self.assertRaises(ValueError):
            self.model.set_linear_int8()
        self.model.set_block_offload(0)
        self.model.set_linear_int8()
        with self.assertRaises(ValueError):
            self.model.set_block_offload(2)
        self.model.set_block_offload(0)  # nothing to do


class ArgumentTest(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("swiftvr_inference_script", _SCRIPT)
        self.inference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.inference)
        self.base = ["--input", "in.mp4", "--output", "out.mp4", "--checkpoint", "ck"]

    def parse(self, *extra):
        return self.inference.parse_args([*self.base, *extra])

    def assert_error(self, *extra):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as caught:
            self.parse(*extra)
        self.assertEqual(caught.exception.code, 2)
        return stderr.getvalue().strip().splitlines()[-1]

    def test_defaults_are_the_original(self):
        args = self.parse()
        self.assertEqual((args.dit_linear, args.decoder_fusion), ("bf16", False))
        args = self.parse("--dit-linear", "int8", "--decoder-fusion", "--dit-offload-blocks", "0")
        self.assertEqual((args.dit_linear, args.decoder_fusion), ("int8", True))
        self.assertFalse(self.parse("--decoder-fusion", "--no-decoder-fusion").decoder_fusion)

    def test_errors(self):
        self.assertIn("--dit-offload-blocks cannot be used with --dit-linear int8",
                      self.assert_error("--dit-linear", "int8", "--dit-offload-blocks", "10"))
        self.assertIn("--torch_compile cannot be used with --dit-linear int8",
                      self.assert_error("--dit-linear", "int8", "--torch_compile"))
        self.assertIn("needs a CUDA --device",
                      self.assert_error("--dit-linear", "int8", "--device", "cpu"))
        self.assertIn("invalid choice", self.assert_error("--dit-linear", "fp8"))
        with mock.patch.object(self.inference.importlib.util, "find_spec", return_value=None):
            self.assertIn("needs Triton", self.assert_error("--dit-linear", "int8"))


if __name__ == "__main__":
    unittest.main()
