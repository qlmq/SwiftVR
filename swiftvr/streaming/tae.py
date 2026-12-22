"""Streaming wrapper around the Restoration-aware Autoencoder.

It runs the encoder/decoder clip-by-clip while passing the MemBlock and TPool
boundary state across chunks, so the result is identical to encoding/decoding
the whole clip at once. The fixed-chunk interface can also bound the work
memory (see ``_BoundedRunner``) without changing the arithmetic.
"""

from typing import Optional

import torch
import torch.nn.functional as F

from ..models.reae import Clamp, MemBlock, TPool, TGrow
from .chunk import ChunkSpec, ChunkType


def apply_parallel_with_boundary(model, x, state=None, start=0):
    """Run ``model`` (a Sequential of streaming blocks) over ``x``.

    ``x`` has shape ``[N, T, C, H, W]``. ``state`` carries the MemBlock/TPool
    boundary buffers from the previous chunk; the updated state is returned.
    ``start`` is the index of ``model[0]`` in the full model (``model`` may be
    a slice of it), so that the state keys stay the same.
    """
    if state is None:
        state = {}
    new_state = {}
    N, T, C, H, W = x.shape
    x = x.reshape(N * T, C, H, W)

    for i, b in enumerate(model, start):
        if isinstance(b, MemBlock):
            NT, C, H, W = x.shape
            T_ = NT // N
            _x = x.reshape(N, T_, C, H, W)
            key = f"mem_{i}"
            if key in state:
                mem = torch.cat([state[key], _x[:, :-1]], dim=1)
            else:
                mem = F.pad(_x, (0, 0, 0, 0, 0, 0, 1, 0), value=0)[:, :T_]
            new_state[key] = _x[:, -1:].detach().clone()
            x = b(x, mem.reshape(NT, C, H, W))
            del mem, _x

        elif isinstance(b, TPool):
            NT, C, H, W = x.shape
            T_ = NT // N
            _x = x.reshape(N, T_, C, H, W)
            key = f"tpool_{i}"
            if key in state and state[key] is not None:
                _x = torch.cat([state[key], _x], dim=1)
                T_ = _x.shape[1]
            n_full = (T_ // b.stride) * b.stride
            rem = T_ - n_full
            new_state[key] = _x[:, n_full:].detach().clone() if rem > 0 else None
            if n_full > 0:
                x = b(_x[:, :n_full].reshape(N * n_full, C, H, W))
            else:
                return None, new_state

        elif isinstance(b, TGrow):
            x = b(x)
        else:
            x = b(x)

    NT, C, H, W = x.shape
    return x.view(N, NT // N, C, H, W), new_state


# --------------------------------------------------------------------------- #
# Memory-bounded execution                                                    #
#                                                                             #
# Every block works on each frame alone except MemBlock (which also reads the #
# previous frame of its own input, kept in the state) and TPool / TGrow       #
# (which merge / split frames). The model is cut after each TPool / TGrow     #
# into segments, and each segment is run on as many frames at a time as fit   #
# a memory budget, depth first, carrying the state. The per-frame blocks at   #
# the end of a segment (upsample, TGrow, convs) are also run in horizontal    #
# bands with a few rows of context. The arithmetic is the same as running    #
# the whole chunk at once.                                                    #
# --------------------------------------------------------------------------- #

def _block_cost(b, c, h, w):
    """Rough peak activation (in elements) of block ``b`` per input frame, and
    the output (channels, height, width, frames per input frame)."""
    hw = h * w
    if isinstance(b, MemBlock):
        n_out = b.conv[-1].out_channels
        return (3 * c + 3 * n_out) * hw, n_out, h, w, 1.0
    if isinstance(b, TPool):
        return 2 * c * hw, b.conv.out_channels, h, w, 1.0 / b.stride
    if isinstance(b, TGrow):
        if b.stride == 1:
            return 2 * c * hw, b.proj.out_channels, h, w, 1.0
        return (1 + 4 * b.stride) * c * hw, b.conv3d.out_channels, h, w, float(b.stride)
    if isinstance(b, torch.nn.Conv2d):
        k, s, p = b.kernel_size[0], b.stride[0], b.padding[0]
        ho, wo = (h + 2 * p - k) // s + 1, (w + 2 * p - k) // s + 1
        return c * hw + b.out_channels * ho * wo, b.out_channels, ho, wo, 1.0
    if isinstance(b, torch.nn.Upsample):
        s = int(b.scale_factor)
        return c * hw * (1 + s * s), c, h * s, w * s, 1.0
    if isinstance(b, torch.nn.ReLU) and b.inplace:
        return c * hw, c, h, w, 1.0
    return 2 * c * hw, c, h, w, 1.0


def _segment_cost(blocks, c, h, w):
    """Peak elements per input frame of running ``blocks``, and the output shape."""
    peak, frames = 0.0, 1.0
    for b in blocks:
        cost, c, h, w, mult = _block_cost(b, c, h, w)
        peak = max(peak, cost * max(frames, frames * mult))
        frames *= mult
    return peak, c, h, w


def _bandable(b) -> bool:
    """Blocks that work on each frame alone and only look at nearby pixels."""
    if isinstance(b, torch.nn.Conv2d):
        return tuple(b.stride) == (1, 1) and b.kernel_size[0] == b.kernel_size[1]
    if isinstance(b, TGrow):
        return b.conv3d is None or tuple(b.conv3d.kernel_size[1:]) == (1, 1)
    if isinstance(b, torch.nn.Upsample):
        return float(b.scale_factor) == int(b.scale_factor)
    return isinstance(b, (torch.nn.ReLU, Clamp))


def _band_geometry(blocks):
    """Output/input row scale of ``blocks`` and the rows of context (in input
    rows) a band needs on each side."""
    scale, radius = 1, 0.0
    for b in blocks:
        if isinstance(b, torch.nn.Upsample):
            scale *= int(b.scale_factor)
        elif isinstance(b, torch.nn.Conv2d):
            radius += (b.kernel_size[0] // 2) / scale
    return scale, int(-(-radius // 1)) + 1


def _cut_segments(blocks):
    """Cut after each TPool / TGrow that has a MemBlock or TPool after it. Each
    segment is ``(start, core, post)``: ``post`` is its longest run of bandable
    blocks at the end."""
    stateful = [i for i, b in enumerate(blocks) if isinstance(b, (MemBlock, TPool))]
    last = stateful[-1] if stateful else -1
    segs, cur, s0 = [], [], 0
    for i, b in enumerate(blocks):
        cur.append(b)
        if i < last and (isinstance(b, TPool) or (isinstance(b, TGrow) and b.stride > 1)):
            segs.append((s0, cur))
            cur, s0 = [], i + 1
    if cur:
        segs.append((s0, cur))

    out = []
    for s0, seg in segs:
        k = len(seg)
        while k > 0 and _bandable(seg[k - 1]):  # MemBlock / TPool are never bandable
            k -= 1
        out.append((s0, seg[:k], seg[k:]))
    return out


def _run_blocks(blocks, x):
    for b in blocks:
        x = b(x)
    return x


def run_banded(blocks, x, band_rows, scale, halo):
    """Run per-frame ``blocks`` on ``x`` ``[NT, C, H, W]`` ``band_rows`` input rows
    at a time, each band with ``halo`` rows of context on both sides."""
    H = x.shape[2]
    if not band_rows or band_rows >= H:
        return _run_blocks(blocks, x)
    out = None
    for r0 in range(0, H, band_rows):
        r1 = min(H, r0 + band_rows)
        a0, a1 = max(0, r0 - halo), min(H, r1 + halo)
        y = _run_blocks(blocks, x[:, :, a0:a1])
        y = y[:, :, (r0 - a0) * scale: y.shape[2] - (a1 - r1) * scale]
        if out is None:
            out = y.new_empty(y.shape[0], y.shape[1], H * scale, y.shape[3])
        out[:, :, r0 * scale: r1 * scale] = y
        del y
    return out


class _BoundedRunner:
    """Runs a streaming Sequential (encoder or decoder) within a memory budget."""

    def __init__(self, model):
        self.segments = []
        for s0, core, post in _cut_segments(list(model)):
            scale, halo = _band_geometry(post)
            self.segments.append((s0, core, post, scale, halo))
        self._plans = {}

    def _plan(self, c, h, w, elem, budget):
        """Frames per step of each segment's core and rows per band of its post."""
        key = (c, h, w, elem, budget)
        if key not in self._plans:
            plan = []
            for _, core, post, _, _ in self.segments:
                peak, c, h, w = _segment_cost(core, c, h, w)
                frames = max(1, int(budget // max(1.0, peak * elem)))
                row_peak, c2, h2, w2 = _segment_cost(post, c, 1, w)
                rows = max(1, int(budget // max(1.0, row_peak * elem)))
                _, c, h, w = _segment_cost(post, c, h, w)
                plan.append((frames, rows))
            self._plans[key] = plan
        return self._plans[key]

    def run(self, x, state, budget=None):
        """Yield the outputs for ``x`` ``[N, T, C, H, W]`` in time order. ``state`` is
        updated in place. ``budget`` (bytes, None = no limit) bounds the work memory."""
        N, T, C, H, W = x.shape
        plan = (self._plan(C, H, W, x.element_size(), int(budget)) if budget
                else [(0, 0)] * len(self.segments))
        yield from self._go(0, x, state, plan)

    def _go(self, k, x, state, plan):
        # A method, not a nested recursive function: a closure that refers to
        # itself is a reference cycle, which kept ``state`` (0.9 GiB of decoder
        # state at 4K) alive after ``reset`` until the garbage collector ran.
        if k == len(self.segments):
            yield x
            return
        s0, core, post, scale, halo = self.segments[k]
        frames, rows = plan[k]
        step = frames or x.shape[1]
        for s in range(0, x.shape[1], step):
            y = x[:, s:s + step]
            if core:
                y, ns = apply_parallel_with_boundary(core, y, state, s0)
                state.update(ns)
                if y is None or not y.shape[1]:
                    continue
            if post:
                n, t = y.shape[:2]
                flat = run_banded(post, y.reshape(n * t, *y.shape[2:]),
                                  max(1, rows // t) if rows else 0, scale, halo)
                y = flat.view(n, -1, *flat.shape[1:])
                del flat
            yield from self._go(k + 1, y, state, plan)
            del y


class StreamingTAE:
    def __init__(self, model):
        self.model = model
        self._enc_st = None
        self._dec_st = None
        self._enc_left = None
        self._first_dec = True
        self._enc_runner = _BoundedRunner(model.encoder)
        self._dec_runner = _BoundedRunner(model.decoder)

    def reset(self):
        self._enc_st = self._dec_st = None
        self._enc_left = None
        self._first_dec = True

    # ----- Fixed-size chunk interface (offline, frame-count preserving) ----- #

    @torch.no_grad()
    def encode_frames(self, x: torch.Tensor, budget: Optional[int] = None) -> Optional[torch.Tensor]:
        """Encode ``x`` ``[N, T, 3, H, W]`` as the frames that follow everything
        encoded since ``reset``; returns the latents completed by these frames.
        Encoding a chunk in several calls gives the same latents as one call.
        ``budget`` (bytes) bounds the work memory."""
        ps = self.model.patch_size
        if ps > 1:
            N, T, C, H, W = x.shape
            x = F.pixel_unshuffle(x.reshape(N * T, C, H, W), ps)
            x = x.reshape(N, T, *x.shape[1:])
        if self._enc_st is None:
            self._enc_st = {}
        parts = list(self._enc_runner.run(x, self._enc_st, budget))
        del x
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)

    @torch.no_grad()
    def encode_chunk_fixed(self, x: torch.Tensor, spec: ChunkSpec,
                           budget: Optional[int] = None) -> torch.Tensor:
        if spec.ctype == ChunkType.LAST:
            x = torch.cat([x, x[:, -1:].expand(-1, 3, -1, -1, -1)], dim=1)
        return self.encode_frames(x, budget)

    def iter_decode_fixed(self, z: torch.Tensor, spec: ChunkSpec, budget: Optional[int] = None):
        """Decode the latents of one chunk, yielding its output frames (in [0, 1])
        in order, a few at a time when ``budget`` (bytes) bounds the work memory."""
        trim = self.model.frames_to_trim if spec.is_first_decode else 0
        if self._dec_st is None:
            self._dec_st = {}
        with torch.no_grad():
            for x in self._dec_runner.run(z, self._dec_st, budget):
                x = self._postprocess(x)
                if trim:
                    cut = min(trim, x.shape[1])
                    x, trim = x[:, cut:], trim - cut
                if x.shape[1]:
                    yield x
                del x

    @torch.no_grad()
    def decode_chunk_fixed(self, z: torch.Tensor, spec: ChunkSpec,
                           budget: Optional[int] = None) -> Optional[torch.Tensor]:
        parts = list(self.iter_decode_fixed(z, spec, budget))
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)

    # ----- Generic streaming interface (online, arbitrary chunk lengths) ---- #

    @torch.no_grad()
    def encode_chunk(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        ps = self.model.patch_size
        if ps > 1:
            N, T, C, H, W = x.shape
            x = F.pixel_unshuffle(x.reshape(N * T, C, H, W), ps)
            x = x.reshape(N, T, *x.shape[1:])
        if self._enc_left is not None:
            x = torch.cat([self._enc_left, x], dim=1)
            self._enc_left = None
        T = x.shape[1]
        rem = T % 4
        if rem:
            keep = T - rem
            if keep > 0:
                self._enc_left = x[:, keep:].detach().clone()
                x = x[:, :keep]
            else:
                self._enc_left = x.detach().clone()
                return None
        z, self._enc_st = apply_parallel_with_boundary(self.model.encoder, x, self._enc_st)
        return z

    @torch.no_grad()
    def flush_encoder(self) -> Optional[torch.Tensor]:
        if self._enc_left is None:
            return None
        x = self._enc_left
        self._enc_left = None
        T = x.shape[1]
        if T % 4:
            p = 4 - T % 4
            x = torch.cat([x, x[:, -1:].expand(-1, p, -1, -1, -1)], dim=1)
        z, self._enc_st = apply_parallel_with_boundary(self.model.encoder, x, self._enc_st)
        return z

    @torch.no_grad()
    def decode_chunk(self, z: torch.Tensor) -> Optional[torch.Tensor]:
        x, self._dec_st = apply_parallel_with_boundary(self.model.decoder, z, self._dec_st)
        if x is None:
            return None
        x = self._postprocess(x)
        if self._first_dec:
            x = x[:, self.model.frames_to_trim:]
            self._first_dec = False
        return x

    def _postprocess(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.clamp(x, 0, 1)
        ps = self.model.patch_size
        if ps > 1:
            N, T, C, H, W = x.shape
            x = F.pixel_shuffle(x.reshape(N * T, C, H, W), ps)
            x = x.reshape(N, T, *x.shape[1:])
        return x
