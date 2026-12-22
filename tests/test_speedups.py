"""The speed-ups keep the results. No weights needed; the CUDA tests are skipped
without CUDA."""

import unittest

import torch
import torch.nn.functional as F

from swiftvr.models import reae
from swiftvr.models import transformer as tr
from swiftvr.streaming import dit


class LayerNormTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_bfloat16_on_cuda_same_as_in_float32(self):
        g = torch.Generator(device="cuda").manual_seed(0)
        for affine in (False, True):
            norm = tr.FP32LayerNorm(3072, 1e-6, elementwise_affine=affine).cuda().bfloat16()
            if affine:
                with torch.no_grad():
                    norm.weight.copy_(1 + 0.1 * torch.randn(3072, device="cuda", generator=g))
                    norm.bias.copy_(0.1 * torch.randn(3072, device="cuda", generator=g))
            for tokens in (1, 7, 1000, 2048, 16320):
                with self.subTest(affine=affine, tokens=tokens):
                    x = (torch.randn(1, tokens, 3072, device="cuda", generator=g) * 3 + 1).bfloat16()
                    ref = F.layer_norm(x.float(), (3072,),
                                       norm.weight.float() if affine else None,
                                       norm.bias.float() if affine else None, 1e-6).bfloat16()
                    self.assertTrue(torch.equal(norm(x), ref))


class TGrowTest(unittest.TestCase):
    def test_leaves_the_cudnn_setting(self):
        layer = reae.TGrow(4, 2)
        x = torch.randn(3, 4, 5, 6)
        before = torch.backends.cudnn.benchmark
        try:
            for flag in (False, True):
                torch.backends.cudnn.benchmark = flag
                with torch.no_grad():
                    y = layer(x)
                self.assertEqual(torch.backends.cudnn.benchmark, flag)
                self.assertEqual(tuple(y.shape), (6, 4, 5, 6))
        finally:
            torch.backends.cudnn.benchmark = before


class StreamingDiTTest(unittest.TestCase):
    def test_blocks_get_a_contiguous_sequence(self):
        torch.manual_seed(0)
        model = tr.WanTransformer3DModel(
            patch_size=(1, 2, 2), num_attention_heads=4, attention_head_dim=16,
            in_channels=4, out_channels=4, text_dim=32, freq_dim=32, ffn_dim=128, num_layers=2,
            rope_max_seq_len=64, self_attn_window_hw=(4, 4)).eval()
        model.prepare_for_inference(attention_backend="sdpa")
        seen = []
        handle = model.blocks[0].register_forward_pre_hook(
            lambda module, args: seen.append(args[0].is_contiguous()))
        x = torch.randn(1, 4, 3, 16, 20)
        prompt = torch.randn(7, 32)
        ts = torch.full((1,), 1000.0)
        with torch.no_grad():
            temb, tp, enc = dit._precompute_cond(model, 1, prompt, ts)
            out = dit._dit_forward_chunk(model, x, temb, tp, enc)
            handle.remove()
            ref = model(x, ts, prompt[None], return_dict=False)[0]
        self.assertEqual(seen, [True])
        torch.testing.assert_close(out, ref)


if __name__ == "__main__":
    unittest.main()
