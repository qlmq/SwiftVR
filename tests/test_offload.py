"""DiT blocks kept in CPU memory (swiftvr.models.offload). The offloading tests
need CUDA (a tiny model; skipped without it); the rest runs on the CPU."""

import unittest

import torch

from swiftvr.models import transformer as tr
from swiftvr.models.offload import spread_indices


class SpreadIndicesTest(unittest.TestCase):
    def test_spread(self):
        self.assertEqual(spread_indices(0, 30), [])
        self.assertEqual(spread_indices(10, 30), [1, 4, 7, 10, 13, 16, 19, 22, 25, 28])
        self.assertEqual(spread_indices(30, 30), list(range(30)))
        self.assertEqual(spread_indices(40, 30), list(range(30)))
        for n in range(1, 16):
            idx = spread_indices(n, 30)
            self.assertEqual(len(idx), n)
            self.assertFalse(any(b - a < 2 for a, b in zip(idx, idx[1:])), idx)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class BlockOffloadTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = tr.WanTransformer3DModel(
            patch_size=(1, 2, 2), num_attention_heads=4, attention_head_dim=16,
            in_channels=4, out_channels=4, text_dim=32, freq_dim=32, ffn_dim=128, num_layers=6,
            rope_max_seq_len=64, self_attn_window_hw=(4, 4)).eval()
        self.model.prepare_for_inference(attention_backend="sdpa")
        self.model.to("cuda")
        g = torch.Generator().manual_seed(1)
        self.x = torch.randn(1, 4, 3, 16, 20, generator=g).cuda()
        self.ts = torch.full((1,), 1000.0, device="cuda")
        self.enc = torch.randn(1, 7, 32, generator=g).cuda()
        self.ref = self.run_model()
        self.weights = {k: v.clone() for k, v in self.model.state_dict().items()}

    def tearDown(self):
        self.model.set_block_offload(0)

    def run_model(self):
        with torch.inference_mode():
            return self.model(self.x, self.ts, self.enc, return_dict=False)[0].clone()

    def test_same_output(self):
        # 3 of 6: one shared buffer; 4 and 6: adjacent blocks, two buffers.
        for count in (1, 3, 4, 6, 0):
            with self.subTest(count=count):
                self.model.set_block_offload(count)
                self.assertEqual(self.model.block_offload, count)
                for _ in range(3):  # the prefetch goes round
                    self.assertTrue(torch.equal(self.run_model(), self.ref))

    def test_less_gpu_memory(self):
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        self.model.set_block_offload(3)
        per_block = sum(p.numel() * p.element_size() for p in self.model.blocks[0].parameters())
        self.assertLessEqual(torch.cuda.memory_allocated(), before - 2 * per_block)

    def test_out_of_order(self):
        self.model.set_block_offload(3)  # blocks 1, 3, 5 share one buffer
        off = self.model._block_offloader
        self.run_model()  # block 1 is prefetched for the next run
        off._before(5)  # a block that is not loaded
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(off.slots[0].cpu(), off.hosts[5]))
        off._after(5)
        self.assertTrue(torch.equal(self.run_model(), self.ref))

    def test_back_on_gpu(self):
        self.model.set_block_offload(4)
        self.model.set_block_offload(0)
        ptrs = [p.data_ptr() for p in self.model.parameters()]
        self.assertEqual(len(ptrs), len(set(ptrs)))  # no shared buffers left
        for k, v in self.model.state_dict().items():
            self.assertTrue(v.is_cuda, k)
            self.assertTrue(torch.equal(v, self.weights[k]), k)
        self.assertTrue(torch.equal(self.run_model(), self.ref))


if __name__ == "__main__":
    unittest.main()
