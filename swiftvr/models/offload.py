"""Keeping some DiT blocks in CPU memory: less VRAM, the same result.

The weights of the chosen blocks live in pinned CPU memory. Their parameters
point into a GPU buffer (a "slot") that these blocks share; before such a block
runs, its weights are copied into its slot. The copy for the next block of a
slot starts on a side stream as soon as the previous one has finished with it,
so it overlaps the blocks computed in between (a block takes 60 ms at 1080p and
290 ms at 4K on an RTX 4070 Ti SUPER; copying one takes about 15 ms). The
weights are the same values, so the output does not change.
"""

import weakref
from typing import List, Sequence

import numpy as np
import torch

_ALIGN = 512


def spread_indices(count: int, total: int) -> List[int]:
    """``count`` of ``range(total)``, evenly spaced (never two adjacent while
    ``count <= total // 2``)."""
    count = max(0, min(count, total))
    return sorted({int((j + 0.5) * total / count) for j in range(count)}) if count else []


def _underlying(block):
    return getattr(block, "_orig_mod", block)


def _unregister(hosts):
    cudart = torch.cuda.cudart()
    for h in hosts:
        try:
            cudart.cudaHostUnregister(h.data_ptr())
        except Exception:  # shutting down
            pass


class BlockOffloader:
    """Keeps ``blocks[i]`` for ``i`` in ``indices`` in pinned CPU memory and
    copies each to its GPU slot just before it runs (forward hooks, so any
    caller of the blocks gets the right weights)."""

    def __init__(self, blocks: Sequence[torch.nn.Module], indices: Sequence[int]):
        self.blocks = blocks
        self.order = sorted(indices)
        if not self.order:
            raise ValueError("no blocks to offload")
        first = dict(_underlying(blocks[self.order[0]]).named_parameters())
        self.device = next(iter(first.values())).device
        if self.device.type != "cuda":
            raise ValueError("block offloading needs the model on a CUDA device")

        # One layout for all the chosen blocks (they have the same parameters).
        self.layout, size = [], 0
        for name, p in first.items():
            nbytes = p.numel() * p.element_size()
            self.layout.append((name, p.shape, p.dtype, size, nbytes))
            size += -(-nbytes // _ALIGN) * _ALIGN
        self.size = size

        chosen = set(self.order)
        n_slots = 2 if any(i + 1 in chosen for i in self.order) else 1
        self.slot_of = {b: j % n_slots for j, b in enumerate(self.order)}
        self.pos = {b: j for j, b in enumerate(self.order)}

        cudart = torch.cuda.cudart()
        self.hosts = {}
        with torch.inference_mode(False), torch.no_grad():
            self.slots = [torch.empty(size, dtype=torch.uint8, device=self.device)
                          for _ in range(n_slots)]
            registered = []
            # Unregisters the pinned memory when this object goes.
            self._finalizer = weakref.finalize(self, _unregister, registered)
            for b in self.order:
                params = dict(_underlying(blocks[b]).named_parameters())
                if [(n, p.shape, p.dtype) for n, p in params.items()] != \
                        [(n, s, d) for n, s, d, _, _ in self.layout]:
                    raise ValueError(f"block {b} does not have the parameters of block {self.order[0]}")
                # numpy (the C runtime's malloc) gives the exact size; torch's
                # pinned allocator rounds up to a power of two.
                host = torch.from_numpy(np.empty(size, dtype=np.uint8))
                err = cudart.cudaHostRegister(host.data_ptr(), size, 0)
                if int(err) != 0:
                    raise RuntimeError(f"cudaHostRegister failed: {err}")
                registered.append(host)
                for name, shape, dtype, off, nbytes in self.layout:
                    p = params[name]
                    if not p.is_contiguous():
                        raise ValueError(f"block {b}: {name} is not contiguous")
                    host[off:off + nbytes].view(dtype).view(shape).copy_(p.detach())
                self.hosts[b] = host
                slot = self.slots[self.slot_of[b]]
                for name, shape, dtype, off, nbytes in self.layout:
                    params[name].data = slot[off:off + nbytes].view(dtype).view(shape)

        self.copy_stream = torch.cuda.Stream(self.device)
        self.loaded = [None] * n_slots
        self.ready = [None] * n_slots
        self.free = [None] * n_slots
        self.handles = []
        for b in self.order:
            blk = blocks[b]
            self.handles.append(blk.register_forward_pre_hook(
                lambda module, args, b=b: self._before(b)))
            self.handles.append(blk.register_forward_hook(
                lambda module, args, output, b=b: self._after(b)))
        for b in self.order[:n_slots]:
            self._load(b)

    @property
    def count(self) -> int:
        return len(self.order)

    def _load(self, b):
        s = self.slot_of[b]
        cs = self.copy_stream
        if self.free[s] is not None:
            cs.wait_event(self.free[s])  # the slot's previous block has run
        with torch.cuda.stream(cs):
            self.slots[s].copy_(self.hosts[b], non_blocking=True)
        ev = torch.cuda.Event()
        ev.record(cs)
        self.ready[s], self.loaded[s] = ev, b

    def _before(self, b):
        s = self.slot_of[b]
        if self.loaded[s] != b:  # not prefetched (blocks run out of order)
            self._load(b)
        torch.cuda.current_stream(self.device).wait_event(self.ready[s])

    def _after(self, b):
        s = self.slot_of[b]
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(self.device))
        self.free[s] = ev
        # Prefetch the next block (in the cyclic order) that uses this slot.
        n = len(self.order)
        j = self.pos[b]
        for t in range(1, n + 1):
            nb = self.order[(j + t) % n]
            if self.slot_of[nb] == s:
                break
        if self.loaded[s] != nb:
            self._load(nb)

    def close(self):
        """Put the weights back on the GPU (each block in its own memory)."""
        for h in self.handles:
            h.remove()
        self.handles = []
        torch.cuda.current_stream(self.device).wait_stream(self.copy_stream)
        with torch.inference_mode(False), torch.no_grad():
            for b in self.order:
                params = dict(_underlying(self.blocks[b]).named_parameters())
                host = self.hosts[b]
                for name, shape, dtype, off, nbytes in self.layout:
                    params[name].data = host[off:off + nbytes].view(dtype).view(shape).to(
                        self.device, copy=True)
        torch.cuda.synchronize(self.device)
        self.hosts, self.slots = {}, []
        self._finalizer()
