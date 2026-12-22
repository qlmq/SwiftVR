"""Input/output utilities for SwiftVR: frame reading, GPU preprocessing and the
output frames.

Supports both video files and image folders (``media.py`` reads them; videos with
PyAV since 2026-12-22, decord before). The video output is ``writer.py``'s (the
original wrote an mp4 with imageio's libx265); a PNG sequence is written here.
"""

import os
import sys
from fractions import Fraction
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .color import RGB48_WHITE
from .media import (
    VIDEO_EXTS,
    iter_video_frames,
    list_image_frames,
    probe_input,
)
from .streaming.chunk import ChunkSpec, build_chunk_specs

# The original release dropped the last (n - 1) % 4 frames and cropped the input
# to a multiple of 8. Now every frame is kept (the tail is padded to 4k + 1 frames
# with the last frame, and the padding is not written) and the size is kept (the
# output is padded to a multiple of 32 and cropped back).
CROP_LQ_MULTIPLE = 1

_INTERP_NEEDS_ALIGN = ("linear", "bilinear", "bicubic", "trilinear")


def is_video_file(filename) -> bool:
    return str(filename).lower().endswith(VIDEO_EXTS)


# --------------------------------------------------------------------------- #
# Frame listing / reading                                                     #
# --------------------------------------------------------------------------- #

def padded_4k_plus_1_count(n: int) -> int:
    """Smallest 4k + 1 that is at least ``n``."""
    return ((n - 1 + 3) // 4) * 4 + 1 if n > 0 else 0


def _crop_size_to_multiple(h: int, w: int, multiple: int) -> Tuple[int, int]:
    if multiple is None or multiple <= 1:
        return h, w
    crop_h, crop_w = (h // multiple) * multiple, (w // multiple) * multiple
    if crop_h <= 0 or crop_w <= 0:
        raise ValueError(f"Invalid crop: {h}x{w}, multiple={multiple}")
    return crop_h, crop_w


def _read_image_chunk_uint8(paths: List[Path], crop_h: int, crop_w: int) -> torch.Tensor:
    arrs = []
    for p in paths:
        with Image.open(p) as img:
            img = img.convert("RGB")
            w, h = img.size
            if h < crop_h or w < crop_w:
                raise ValueError(f"Frame too small: {p}, frame={h}x{w}, crop={crop_h}x{crop_w}")
            arrs.append(np.asarray(img.crop((0, 0, crop_w, crop_h)), dtype=np.uint8))
    return torch.from_numpy(np.stack(arrs, axis=0)).contiguous()


def get_video_info(video_path, fallback_fps=30, info=None) -> Tuple[int, int, int, Fraction]:
    """Return (total_frames, lq_height, lq_width, fps) with sizes cropped to a
    multiple of ``CROP_LQ_MULTIPLE`` (1: not cropped). ``fallback_fps`` is the frame
    rate of an image folder (a video keeps its own); ``info``: ``probe_input``'s
    result, when already at hand."""
    path = Path(video_path)
    if info is None:
        info = probe_input(path, fallback_fps if path.is_dir() else None)
    crop_h, crop_w = _crop_size_to_multiple(info.height, info.width, CROP_LQ_MULTIPLE)
    return info.frames, crop_h, crop_w, info.fps


def selected_output_frame_names(input_folder) -> List[str]:
    return [f"{p.stem}.png" for p in list_image_frames(Path(input_folder))]


def iter_video_clips_fixed_scheme(
    video_path, clip_len: int, total_frames: int, crop_h: int, crop_w: int,
    source_frames: Optional[int] = None,
) -> Iterator[Tuple[ChunkSpec, torch.Tensor]]:
    """Yield ``(spec, raw_uint8_frames)`` for each fixed-size chunk.

    ``raw_uint8_frames`` is a CPU ``[T, H, W, 3]`` uint8 tensor. Frames from
    ``source_frames`` on (the padding up to ``total_frames``) repeat the last one.
    """
    path = Path(video_path)
    specs = build_chunk_specs(total_frames, clip_len)
    last = (total_frames if source_frames is None else int(source_frames)) - 1

    def indices(spec):
        return [min(i, last) for i in range(spec.frame_start, spec.frame_start + spec.frame_count)]

    if path.is_dir():
        all_paths = list_image_frames(path)
        for spec in specs:
            yield spec, _read_image_chunk_uint8([all_paths[i] for i in indices(spec)], crop_h, crop_w)
        return

    # A video is decoded once, in order (the clips follow each other).
    wanted = last + 1
    frames = iter_video_frames(path)
    read, previous = 0, None
    try:
        for spec in specs:
            batch = []
            for _ in range(spec.frame_count):
                if read < wanted:
                    rgb = next(frames, None)
                    if rgb is None:
                        if previous is None:
                            raise ValueError(f"No frames could be decoded from {path}")
                        sys.stderr.write(
                            f"Warning: {path} decoded to {read} frames, not the {wanted} "
                            "counted; its last frame is repeated in their place.\n")
                        sys.stderr.flush()
                        wanted = read
                    else:
                        previous = rgb
                        read += 1
                batch.append(previous)
            clip = torch.from_numpy(np.stack(batch))
            yield spec, clip[:, :crop_h, :crop_w, :].contiguous()
    finally:
        frames.close()


# --------------------------------------------------------------------------- #
# GPU preprocessing                                                           #
# --------------------------------------------------------------------------- #

def preprocess_clip_uint8(frames_uint8, out_h, out_w, mode, pad_h, pad_w, dtype):
    """``[T, H, W, 3]`` uint8 (CUDA) -> ``[1, T, 3, out_h+pad_h, out_w+pad_w]``
    float in [0, 1]. Resizing and padding (edge replication) run on the GPU."""
    frames = frames_uint8.permute(0, 3, 1, 2).contiguous().to(dtype=dtype)
    _, _, h, w = frames.shape
    if (h, w) != (out_h, out_w):
        if mode in _INTERP_NEEDS_ALIGN:
            frames = F.interpolate(frames, size=(out_h, out_w), mode=mode, align_corners=False)
        else:
            frames = F.interpolate(frames, size=(out_h, out_w), mode=mode)
    frames = frames / 255.0
    if pad_h > 0 or pad_w > 0:
        # Repeat the edge pixels (the original release padded with zeros, which
        # leaves dark artifacts in the last rows / columns of the output).
        frames = F.pad(frames, (0, pad_w, 0, pad_h), mode="replicate")
    return frames.unsqueeze(0)


# --------------------------------------------------------------------------- #
# Output                                                                      #
# --------------------------------------------------------------------------- #

def crop_spatial_padding_ntchw(video, pad_h=0, pad_w=0):
    if video is None:
        return None
    if pad_h > 0:
        video = video[:, :, :, :-pad_h, :]
    if pad_w > 0:
        video = video[:, :, :, :, :-pad_w]
    return video


def ntchw_to_uint8_frames(video):
    if video is None or video.numel() == 0 or video.shape[1] == 0:
        return None
    video = video[0].permute(0, 2, 3, 1).contiguous()
    return (video * 255).clamp(0, 255).to(torch.uint8).cpu().numpy()


def iter_output_frames(video, high_bit_depth=False):
    """The frames of a ``[1, T, 3, H, W]`` video in [0, 1] as ``[H, W, 3]`` arrays for
    ``writer.VideoWriter``: uint8 as the original release made them (``ntchw_to_uint8_frames``),
    or with ``high_bit_depth`` (a 10-bit output) uint16 with white at ``RGB48_WHITE``, one
    frame at a time."""
    if video is None or video.numel() == 0 or video.shape[1] == 0:
        return
    if not high_bit_depth:
        yield from ntchw_to_uint8_frames(video)
        return
    for index in range(video.shape[1]):
        frame = video[0, index].permute(1, 2, 0).to(torch.float32)
        frame = frame.mul_(RGB48_WHITE).round_().clamp_(0, RGB48_WHITE)
        yield frame.to(torch.uint16).numpy()


def _normalize_png_name(name: str) -> str:
    name = str(name)
    return name if name.lower().endswith(".png") else f"{name}.png"


def append_chunk_to_png_dir(video_ntchw, output_dir, start_idx=0, pad_h=0, pad_w=0,
                            frame_names: Optional[List[str]] = None,
                            written_once: Optional[set] = None):
    os.makedirs(output_dir, exist_ok=True)
    frames = ntchw_to_uint8_frames(crop_spatial_padding_ntchw(video_ntchw, pad_h, pad_w))
    if frames is None:
        return 0, 0

    saved = 0
    for i, frame in enumerate(frames):
        idx = int(start_idx + i)
        if frame_names is not None:
            if idx >= len(frame_names):
                continue
            file_name = _normalize_png_name(frame_names[idx])
        else:
            file_name = f"{idx:05d}.png"
        out_path = os.path.join(output_dir, file_name)
        key = os.path.abspath(out_path)
        if written_once is not None and key in written_once:
            continue
        Image.fromarray(frame).save(out_path, format="PNG", compress_level=0, optimize=False)
        if written_once is not None:
            written_once.add(key)
        saved += 1
    return saved, int(frames.shape[0])
