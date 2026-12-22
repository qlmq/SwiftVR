"""Command-line entry point for SwiftVR inference.

Thin wrapper around ``swiftvr.SwiftVRPipeline``; all defaults live in
``SwiftVRPipeline.restore_video``.

    python scripts/inference.py \
        --input low_quality.mp4 --output restored.mp4 \
        --checkpoint checkpoints/ --upscale 4 --clip-len 24 --dtype bfloat16

Modified in this fork (2026-12-22): the output's encoder options (``--video-codec``
and the others of ``swiftvr/encoding.py``, the same as the RelayVSR and ReCaVSR forks';
with none given, libx265 CRF 20 8-bit 4:2:0 as before, now tagged BT.709) instead of
``--quality``, ``--save-format`` and ``--ffmpeg-preset``; ``--progress-json`` (progress
lines for a front end, and "cancel" on stdin); the arguments, the input and the encoder
are checked before PyTorch and the models load; ``--height`` (the output size from a
height, as in the RelayVSR and ReCaVSR forks); ``--dit-linear int8`` and
``--decoder-fusion`` (faster; the output changes slightly).
"""

import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

# Less fragmentation of the CUDA memory (the transformer alone takes ~9.4 GiB);
# an explicit setting in the environment wins.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Only what checking the arguments and the input needs. PyTorch and the models take
# about 6.5 s to import: main imports them after the cancel watch has started, so
# that --help, a wrong argument and a cancel right after the start are quick.
from swiftvr.color import probe_colors  # noqa: E402
from swiftvr.encoding import VideoEncoder, add_video_encoder_args  # noqa: E402
from swiftvr.media import frame_rate, output_file, probe_input, size_for_height  # noqa: E402
from swiftvr.progress import (  # noqa: E402
    CANCELED_EXIT_CODE,
    PROGRESS_PREFIX,
    emit_progress,
    print_line,
    run,
)


def _parse_resolution(value):
    if value is None:
        return None
    w, h = value.lower().split("x")
    return int(w), int(h)


def build_parser():
    p = argparse.ArgumentParser(description="SwiftVR streaming video restoration.")

    p.add_argument("--input", required=True, help="Low-quality video file or image folder.")
    p.add_argument("--output", required=True,
                   help="Output video (.mp4, .mov or .mkv; ffv1 .mkv or .mp4, AV1 not .mov), "
                        "or a directory for <input name>.mp4 (with --png: the PNG directory).")
    p.add_argument("--checkpoint", required=True, help="Checkpoint directory (see README layout).")

    size = p.add_mutually_exclusive_group()
    size.add_argument("--resolution", type=str, default=None,
                      help="Output resolution as WxH (e.g. 1920x1080). Overrides --upscale.")
    size.add_argument("--height", type=int, default=None,
                      help="Output height, such as 1080 or 2160; the width follows the input's "
                           "display aspect ratio, rounded to an even number. Overrides --upscale.")
    p.add_argument("--upscale", type=int, default=4,
                   help="Upscale factor when neither --resolution nor --height is given.")
    p.add_argument("--clip-len", type=int, default=24, help="MIDDLE chunk size (multiple of 4).")
    p.add_argument("--dit-overlap", type=int, default=0, help="Temporal overlap (latents) for blending.")

    p.add_argument("--fps", type=str, default=None,
                   help="Output fps, such as 24 or 30000/1001 (defaults to the source's; "
                        "30 for image folders).")
    p.add_argument("--png", action="store_true",
                   help="Write a PNG sequence instead of a video (the encoder options do not apply).")
    p.add_argument("--queue-size", type=int, default=3, help="Pipeline queue depth.")
    p.add_argument("--vae-budget", type=int, default=256,
                   help="Work memory (MiB) of the autoencoder per step; does not change the "
                        "result. 0 = whole chunks at once (original behaviour, more VRAM).")
    p.add_argument("--dit-token-chunk", type=int, default=None,
                   help="Run the per-token parts of the DiT blocks this many tokens at a time "
                        "(less VRAM). Default: 2048 above 1080p, else off. 0 = off.")
    p.add_argument("--dit-offload-blocks", type=int, default=None,
                   help="Keep this many of the 30 DiT blocks in CPU memory and copy each to the "
                        "GPU just before it runs: about 0.31 GiB less VRAM per block, less a "
                        "shared GPU buffer of one block (two above 15 blocks); the same result "
                        "and about the same speed. Default: 10 above 1080p, else 0. 0 = off.")
    p.add_argument("--dit-linear", choices=["bf16", "int8"], default="bf16",
                   help="The DiT blocks' linear layers. int8: weights and activations in INT8 "
                        "(Triton kernels): the DiT about twice as fast and 4 GiB less VRAM; the "
                        "output changes slightly. Not with --dit-offload-blocks or "
                        "--torch_compile. Default: bf16 (the original).")
    p.add_argument("--decoder-fusion", action=argparse.BooleanOptionalAction, default=False,
                   help="Run the autoencoder decoder's time upsampling (nearest + 3x1x1 Conv3d) "
                        "as one 1x1 convolution with summed weights: the same formula, decoding "
                        "20-35%% faster; the output differs by rounding (a little closer "
                        "to float32 than the original). Default: off (the original).")
    p.add_argument("--attention_backend", type=str, default="auto", choices=["auto", "sdpa", "flash_attn_2", "flash_attn_3", "sageattention", "xformers"],
                    help="Attention backend. 'auto' lets SwiftVR pick the fastest available backend.",)
    p.add_argument("--torch_compile", action="store_true", help="Enable torch.compile. Disabled by default to avoid long recompilation on dynamic paths.",)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--quiet", action="store_true")
    p.add_argument(
        "--progress-json", action="store_true",
        help=f"Also print machine-readable progress lines ('{PROGRESS_PREFIX}{{json}}') with "
             "the events start, temporary, chunk (one per clip) and done, and stop like "
             f"Ctrl+C (exit status {CANCELED_EXIT_CODE}) when a 'cancel' line arrives on stdin.")
    add_video_encoder_args(p)
    return p


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.resolution is not None:
        try:
            width, height = _parse_resolution(args.resolution)
        except ValueError:
            width = height = 0
        if width < 1 or height < 1:
            parser.error(f"--resolution must be WxH, such as 1920x1080, not {args.resolution}")
    if args.height is not None and args.height < 1:
        parser.error("--height must be >= 1")
    if args.upscale < 1:
        parser.error("--upscale must be >= 1")
    if args.clip_len < 4 or args.clip_len % 4:
        parser.error("--clip-len must be a multiple of 4")
    if args.dit_overlap < 0 or args.queue_size < 1:
        parser.error("--dit-overlap must be >= 0 and --queue-size >= 1")
    if args.vae_budget < 0:
        parser.error("--vae-budget must be >= 0")
    if args.dit_token_chunk is not None and args.dit_token_chunk < 0:
        parser.error("--dit-token-chunk must be >= 0")
    if args.dit_offload_blocks is not None and not 0 <= args.dit_offload_blocks <= 30:
        parser.error("--dit-offload-blocks must be from 0 to 30")
    if args.dit_linear == "int8":
        if args.dit_offload_blocks:
            parser.error("--dit-offload-blocks cannot be used with --dit-linear int8")
        if args.torch_compile:
            parser.error("--torch_compile cannot be used with --dit-linear int8")
        if not args.device.startswith("cuda"):
            parser.error("--dit-linear int8 needs a CUDA --device")
        if importlib.util.find_spec("triton") is None:
            parser.error("--dit-linear int8 needs Triton (on Windows: triton-windows)")
    if args.fps is not None:
        try:
            frame_rate(args.fps)
        except (ValueError, ZeroDivisionError):
            parser.error(f"--fps must be a positive number, not {args.fps}")
    return args


CHECKPOINT_FILES = ("reae.safetensors", "prompt_embedding.safetensors", "transformer")


def main(args):
    missing = [name for name in CHECKPOINT_FILES if not (Path(args.checkpoint) / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"SwiftVR checkpoint not found in {args.checkpoint}: {', '.join(missing)}")
    encoder = VideoEncoder.from_args(args)
    video = output_file(args.input, args.output, args.png)
    if video is not None:
        encoder.validate(video)
    info = probe_input(args.input, args.fps)
    resolution = _parse_resolution(args.resolution)
    if args.height is not None:
        resolution = size_for_height(info, args.height)
    out_w, out_h = resolution or (info.width * args.upscale, info.height * args.upscale)
    if video is not None:
        if Path(video).resolve() == Path(args.input).resolve():
            raise ValueError("Input and output must differ.")
        encoder = encoder.for_size(out_h, out_w)
        encoder.preflight(info.fps)
        print_line(f"Encoder: {encoder.describe()}, BT.709 limited range")
    colors, hdr = probe_colors(args.input)
    if colors is not None:
        print_line(f"Input colors: {colors}")
    if hdr is not None:
        sys.stderr.write(
            f"Warning: the input is HDR ({hdr}); it is processed as SDR and written as "
            "BT.709 SDR, so its colors and brightness will be wrong.\n")
        sys.stderr.flush()

    emit = args.progress_json
    total = info.frames  # the output has every frame of the input
    emit_progress(emit, "start", input=str(args.input), output=str(video or args.output),
                  total_frames=total, total_exact=True)

    import torch

    from swiftvr import SwiftVRPipeline

    # With the device, the transformer's weights go straight to the GPU.
    pipe = SwiftVRPipeline.from_pretrained(
        args.checkpoint, device=args.device, dtype=args.dtype,
        attention_backend=args.attention_backend,
        torch_compile=args.torch_compile)
    pipe.set_dit_linear(args.dit_linear)
    pipe.set_decoder_fusion(args.decoder_fusion)

    def on_temporary(path):
        emit_progress(emit, "temporary", path=str(path))

    def on_clip(index, frames, produced, seconds):
        print_line(f"frames {produced}/{total} (clip {index}: {frames} frames in {seconds:.2f}s)")
        emit_progress(emit, "chunk", index=index, frames=frames, produced=produced,
                      seconds=round(seconds, 3), total_frames=total, total_exact=True)

    cuda = pipe.device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(pipe.device)
    started = time.perf_counter()
    stats = pipe.restore_video(
        args.input, args.output,
        resolution=resolution,
        upscale=args.upscale,
        clip_len=args.clip_len,
        dit_overlap=args.dit_overlap,
        fps=info.fps,
        png_save=args.png,
        encoder=encoder,
        queue_size=args.queue_size,
        verbose=not args.quiet,
        vae_budget_mb=args.vae_budget,
        dit_token_chunk=args.dit_token_chunk,
        dit_offload_blocks=args.dit_offload_blocks,
        info=info,
        on_temporary=on_temporary,
        on_clip=on_clip,
    )
    seconds = time.perf_counter() - started
    extra = {}
    if cuda:
        gib = 1024 ** 3
        extra["vram_peak_gib"] = round(torch.cuda.max_memory_allocated(pipe.device) / gib, 2)
        extra["vram_reserved_peak_gib"] = round(torch.cuda.max_memory_reserved(pipe.device) / gib, 2)
    emit_progress(emit, "done", frames=stats["frames"], fps=round(stats["frames"] / seconds, 4),
                  output=stats["output"], inference_seconds=round(seconds, 3), **extra)
    print_line(f"\nDone. {stats['frames']} frames in {stats['seconds']:.2f}s "
               f"({stats['fps']:.2f} fps) -> {stats['output']}")


if __name__ == "__main__":
    args = parse_args()
    run(main, args, args.progress_json)
