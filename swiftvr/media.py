# Added in this fork (2026-12-22). Licensed under the Apache License, Version 2.0, like
# the rest of SwiftVR (see LICENSE).
"""The input's facts and frames, and the output's file, without PyTorch (the command line
reads them before it imports PyTorch).

Videos are read with PyAV and turned into RGB with their own color matrix and range
(``color.RGBDecoder``: untagged video is BT.709 from 720 lines up, BT.601 below), as
in the RelayVSR and ReCaVSR forks; the output is written as BT.709 (``writer.py``).
The original release read videos with decord, whose RGB is BT.601 whatever the
video, and wrote untagged BT.601 YUV, which players show as BT.709 at HD sizes.
Image folders are read with Pillow.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterator, List, Optional

import av
import numpy as np
from PIL import Image

from .color import RGBDecoder

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")
# The original release kept only the first 4k + 1 images of a folder.
KEEP_MAX_4K1 = False
FALLBACK_FPS = Fraction(30)  # image folders, and videos without a frame rate


@dataclass(frozen=True)
class InputInfo:
    frames: int  # every frame of the input (counted, not estimated)
    height: int
    width: int
    fps: Fraction
    pixel_aspect: Fraction = Fraction(1)  # a pixel's width / height


def size_for_height(info: InputInfo, height: int):
    """(width, height) of an output ``height`` rows high with the input's display
    aspect ratio in square pixels, the width rounded to an even number (as the
    ReCaVSR fork's ``--height``)."""
    width = Fraction(height * info.width, info.height) * info.pixel_aspect
    return max(2, 2 * math.floor(width / 2 + Fraction(1, 2))), height


def _is_valid_image_file(path: Path) -> bool:
    if not path.is_file() or path.name.startswith("."):
        return False
    return path.suffix.lower() in IMAGE_EXTS


def _numeric_sort_key(path: Path):
    try:
        return int(path.stem)
    except ValueError:
        return path.name


def _max_4k_plus_1_count(n: int) -> int:
    return ((n - 1) // 4) * 4 + 1 if n > 0 else 0


def list_image_frames(folder_path) -> List[Path]:
    folder = Path(folder_path)
    frames = sorted((p for p in folder.iterdir() if _is_valid_image_file(p)), key=_numeric_sort_key)
    if KEEP_MAX_4K1:
        frames = frames[:_max_4k_plus_1_count(len(frames))]
    return frames


def frame_rate(value) -> Fraction:
    """A positive frame rate from a number or a text such as 30000/1001 or 29.97."""
    rate = Fraction(str(value))
    if rate <= 0:
        raise ValueError(f"The frame rate must be positive, not {value}.")
    return rate


def _video_stream(container):
    if not container.streams.video:
        raise ValueError("The input has no video stream.")
    return container.streams.video[0]


def probe_input(path, fps=None) -> InputInfo:
    """Frames, size and frame rate of a video or an image folder; ``fps`` overrides the
    video's frame rate (an image folder's is 30 unless given).

    A video's frames are counted from its packets, without decoding them (a few seconds
    for a long video), so that the output has as many frames as the input."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input not found: {path}")
    override = None if fps is None else frame_rate(fps)
    if path.is_dir():
        images = list_image_frames(path)
        if not images:
            raise ValueError(f"No valid image frames in: {path}")
        with Image.open(images[0]) as image:
            width, height = image.size
        return InputInfo(len(images), height, width, override or FALLBACK_FPS)
    with av.open(str(path)) as container:
        stream = _video_stream(container)
        width, height = stream.codec_context.width, stream.codec_context.height
        rate = override or stream.average_rate or stream.guessed_rate
        if not rate or not math.isfinite(float(rate)) or rate <= 0:
            rate = FALLBACK_FPS
        aspect = stream.sample_aspect_ratio
        frames = sum(1 for packet in container.demux(stream)
                     if packet.size and not packet.is_discard)
    if frames <= 0:
        raise ValueError(f"No frames in {path}")
    return InputInfo(frames, height, width, Fraction(rate),
                     Fraction(aspect) if aspect and aspect > 0 else Fraction(1))


def iter_video_frames(path) -> Iterator[np.ndarray]:
    """The video's frames as uint8 RGB [H, W, 3], in order."""
    with av.open(str(path)) as container:
        stream = _video_stream(container)
        stream.thread_type = "AUTO"
        to_rgb = RGBDecoder()
        for frame in container.decode(stream):
            yield to_rgb(frame)


def output_file(input_path, output_path, png_save: bool = False) -> Optional[Path]:
    """The video file an ``--output`` names: itself when it ends with a video suffix, else
    ``<input's name>.mp4`` in that folder; None for a PNG sequence."""
    if png_save:
        return None
    output_path = Path(output_path)
    if output_path.suffix.lower() in VIDEO_EXTS:
        return output_path
    return output_path / f"{Path(input_path).stem}.mp4"
