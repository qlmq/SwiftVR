"""Four-stage pipelined runner: reader -> H2D -> GPU -> writer.

Overlaps host reading, host->device copy, GPU restoration and disk writing on
separate threads/CUDA streams to maximise sustained throughput.

Since 2026-12-22 the writer stage hands the frames to ``writer.VideoWriter`` (the
encoders of ``encoding.py``, into a temporary file next to the output that is moved
into place when the video is complete) and reports each clip it has written.
"""

import contextlib
import sys
import time
import queue
import threading
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import os

import torch

from .streaming.chunk import ChunkType
from .encoding import VideoEncoder
from .io import (
    iter_video_clips_fixed_scheme,
    preprocess_clip_uint8,
    crop_spatial_padding_ntchw,
    iter_output_frames,
    append_chunk_to_png_dir,
)
from .progress import print_line
from .writer import VideoWriter


def cuda_synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def enable_max_fps_runtime(allow_tf32=True):
    if torch.cuda.is_available():
        # No cuDNN autotuning: it took about 2 s in the first clip (each
        # convolution shape is timed once), and the heuristics' kernels are as
        # fast except for the decoder's temporal convolution, which turns it on
        # for itself (``models.reae.TGrow``).
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def _event_elapsed_seconds(start_event, end_event):
    try:
        end_event.synchronize()
        return start_event.elapsed_time(end_event) / 1000.0
    except Exception:
        return 0.0


@dataclass
class _Item:
    clip_idx: int
    spec: object = None
    cpu_rgb: Optional[torch.Tensor] = None
    gpu_rgb: Optional[torch.Tensor] = None
    rgb_out_gpu: Optional[torch.Tensor] = None
    rgb_out_cpu: Optional[torch.Tensor] = None
    h2d_event: Optional[torch.cuda.Event] = None
    d2h_event: Optional[torch.cuda.Event] = None
    timings: Dict[str, float] = field(default_factory=dict)
    stop: bool = False


def _stop_item():
    return _Item(clip_idx=-1, stop=True)


_DEBUG_MEM = os.environ.get("SWIFTVR_DEBUG_MEM", "") not in ("", "0")


def _mem_mark(label):
    """With SWIFTVR_DEBUG_MEM=1, print the CUDA allocation peak since the last mark."""
    if _DEBUG_MEM and torch.cuda.is_available():
        gib = 1024 ** 3
        print(f"  [mem] {label}: peak {torch.cuda.max_memory_allocated() / gib:.2f}GiB "
              f"now {torch.cuda.memory_allocated() / gib:.2f}GiB "
              f"reserved {torch.cuda.memory_reserved() / gib:.2f}GiB", flush=True)
        torch.cuda.reset_peak_memory_stats()


def _put(q, item, stop_event) -> bool:
    """``q.put`` that gives up (returns False) once ``stop_event`` is set."""
    while not stop_event.is_set():
        try:
            q.put(item, timeout=0.1)
            return True
        except queue.Full:
            pass
    return False


def _get(q, stop_event):
    """``q.get`` that returns None once ``stop_event`` is set."""
    while not stop_event.is_set():
        try:
            return q.get(timeout=0.1)
        except queue.Empty:
            pass
    return None


def _encode_group_frames(out_h, out_w, pad_h, pad_w, budget):
    """Frames to preprocess and encode at a time (the encoder keeps the frames of
    an unfinished latent in its state, so any number works)."""
    frame_bytes = 3 * (out_h + pad_h) * (out_w + pad_w) * 2
    return max(1, int(budget // max(1, 4 * frame_bytes)))


def run_pipeline(
    *,
    video_path,
    final_output_path,
    png_output_dir,
    tae_stream,
    dit_stream,
    prompt_emb,
    device,
    dtype,
    total_frames: int,
    clip_len: int,
    lq_h: int,
    lq_w: int,
    out_h: int,
    out_w: int,
    pad_h: int,
    pad_w: int,
    upscale_mode: str,
    source_fps: float,
    png_save: bool,
    encoder: Optional[VideoEncoder] = None,
    queue_size: int = 3,
    png_frame_names: Optional[List[str]] = None,
    verbose: bool = True,
    source_frames: Optional[int] = None,
    vae_budget: Optional[int] = None,
    release_cache: bool = False,
    on_temporary: Optional[Callable] = None,
    on_clip: Optional[Callable] = None,
):
    """Restore ``video_path`` chunk by chunk on four threads.

    ``total_frames`` (4k + 1) frames are processed; frames past the
    ``source_frames`` of the input repeat its last frame and are not written.
    ``vae_budget`` (bytes, None = no limit) bounds the autoencoder's work memory.
    ``release_cache`` returns the cached CUDA memory between the encode, DiT and
    decode steps (less fragmentation at high resolutions, a little slower).

    The video is encoded with ``encoder`` (None: the defaults, libx265 as the
    original release) at ``source_fps`` (a Fraction for an exact rate) into a
    temporary file, whose path goes to ``on_temporary(path)``; it replaces
    ``final_output_path`` once complete, and is removed after an error or a cancel.
    ``on_clip(clip index, frames, frames written so far, seconds since the last
    clip)`` is called (on the writer's thread) after each clip's frames are written.
    """
    source_frames = total_frames if source_frames is None else int(source_frames)
    q_read = queue.Queue(maxsize=max(1, queue_size))
    q_gpu = queue.Queue(maxsize=max(1, queue_size))
    q_write = queue.Queue(maxsize=max(1, queue_size))

    stage_errors = []
    stop_event = threading.Event()
    frames_state = {"next_idx": 0, "saved": 0}
    png_written_once = set()

    use_cuda = torch.cuda.is_available() and device.type == "cuda"
    h2d_stream = torch.cuda.Stream(device=device) if use_cuda else None
    d2h_stream = torch.cuda.Stream(device=device) if use_cuda else None

    def record_error(stage_name, exc):
        # Never blocks: the other stages see stop_event and leave their loops.
        stage_errors.append((stage_name, exc))
        stop_event.set()

    def reader_worker():
        try:
            clips = iter_video_clips_fixed_scheme(
                video_path, clip_len=clip_len, total_frames=total_frames, crop_h=lq_h, crop_w=lq_w,
                source_frames=source_frames)
            for spec, cpu_rgb in clips:
                if stop_event.is_set():
                    return
                try:
                    cpu_rgb = cpu_rgb.pin_memory()
                except Exception:
                    pass
                if not _put(q_read, _Item(clip_idx=spec.clip_idx, spec=spec, cpu_rgb=cpu_rgb), stop_event):
                    return
            _put(q_read, _stop_item(), stop_event)
        except BaseException as e:
            record_error("reader", e)

    def h2d_worker():
        try:
            while True:
                item = _get(q_read, stop_event)
                if item is None:
                    return
                if item.stop:
                    _put(q_gpu, _stop_item(), stop_event)
                    return
                if use_cuda:
                    se = torch.cuda.Event(enable_timing=True)
                    ee = torch.cuda.Event(enable_timing=True)
                    with torch.cuda.stream(h2d_stream):
                        se.record(h2d_stream)
                        item.gpu_rgb = item.cpu_rgb.to(device=device, non_blocking=True)
                        ee.record(h2d_stream)
                    item.h2d_event = ee
                    item.timings["_h2d"] = (se, ee)
                else:
                    item.gpu_rgb = item.cpu_rgb.to(device=device)
                item.cpu_rgb = None
                if not _put(q_gpu, item, stop_event):
                    return
        except BaseException as e:
            record_error("h2d", e)

    def _encode(gpu_rgb, spec):
        """Preprocess and encode the clip a few frames at a time; returns the
        latents ``[1, n, C, h, w]``."""
        if spec.ctype == ChunkType.LAST:
            # The LAST chunk is completed to 4b + 4 frames with its last frame.
            gpu_rgb = torch.cat([gpu_rgb, gpu_rgb[-1:].expand(3, -1, -1, -1)], dim=0)
        step = (_encode_group_frames(out_h, out_w, pad_h, pad_w, vae_budget)
                if vae_budget else gpu_rgb.shape[0])
        zs = []
        for s in range(0, gpu_rgb.shape[0], step):
            clip_rgb = preprocess_clip_uint8(
                gpu_rgb[s:s + step], out_h=out_h, out_w=out_w, mode=upscale_mode,
                pad_h=pad_h, pad_w=pad_w, dtype=dtype)
            z = tae_stream.encode_frames(clip_rgb, vae_budget)
            del clip_rgb
            if z is not None:
                zs.append(z)
        return zs[0] if len(zs) == 1 else torch.cat(zs, dim=1)

    def _decode_to_host(z_ntchw, spec, n_lat_in):
        """Decode the latents part by part, copying each part to one pinned host
        buffer as soon as it is ready. Returns (buffer, frames, done_event)."""
        n_out = 4 * n_lat_in - (tae_stream.model.frames_to_trim if spec.is_first_decode else 0)
        shape = (1, n_out, 3, out_h, out_w)
        try:
            buf = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=use_cuda)
        except Exception:
            buf = torch.empty(shape, dtype=dtype, device="cpu")
        cur = torch.cuda.current_stream(device=device) if use_cuda else None
        off = 0
        for part in tae_stream.iter_decode_fixed(z_ntchw, spec, vae_budget):
            part = crop_spatial_padding_ntchw(part, pad_h, pad_w)
            if not part.is_contiguous():
                part = part.contiguous()
            n = part.shape[1]
            if use_cuda:
                d2h_stream.wait_stream(cur)
                with torch.cuda.stream(d2h_stream):
                    buf[:, off:off + n].copy_(part, non_blocking=True)
                part.record_stream(d2h_stream)
            else:
                buf[:, off:off + n].copy_(part)
            off += n
            del part
        done = None
        if use_cuda:
            done = torch.cuda.Event()
            done.record(d2h_stream)
        return (buf if off == n_out else buf[:, :off]), off, done

    def gpu_worker():
        try:
            tae_stream.reset()
            dit_stream.reset()
            n_lat = clip_len // 4
            prev_lq_lat = None
            emitted = 0

            while True:
                item = _get(q_gpu, stop_event)
                if item is None:
                    return
                if item.stop:
                    break

                if item.h2d_event is not None:
                    cur = torch.cuda.current_stream(device=device)
                    cur.wait_event(item.h2d_event)
                    # Allocated on the copy stream, read on this one.
                    item.gpu_rgb.record_stream(cur)
                spec = item.spec

                if use_cuda:
                    t_start = torch.cuda.Event(enable_timing=True)
                    t_end = torch.cuda.Event(enable_timing=True)
                    t_start.record(torch.cuda.current_stream(device=device))
                else:
                    t0 = time.perf_counter()

                _mem_mark(f"clip {item.clip_idx} before")
                z = _encode(item.gpu_rgb, spec)
                item.gpu_rgb = None
                n_lat_in = z.shape[1]
                _mem_mark(f"clip {item.clip_idx} encode")
                if release_cache and use_cuda:
                    torch.cuda.empty_cache()

                if spec.ctype == ChunkType.LAST:
                    z_ntchw = dit_stream.denoise_last_chunk(
                        z, spec, prompt_emb, prev_lq_lat, n_lat, device, dtype)
                else:
                    z_bcfhw = z.permute(0, 2, 1, 3, 4).contiguous()
                    z_den = dit_stream.denoise(z_bcfhw, prompt_emb)
                    z_ntchw = z_den.permute(0, 2, 1, 3, 4).contiguous()
                    prev_lq_lat = z_bcfhw[:, :, -n_lat:].clone()
                    del z_bcfhw, z_den
                del z
                _mem_mark(f"clip {item.clip_idx} dit")
                if release_cache and use_cuda:
                    torch.cuda.empty_cache()

                item.rgb_out_cpu, out_n, item.d2h_event = _decode_to_host(z_ntchw, spec, n_lat_in)
                del z_ntchw
                _mem_mark(f"clip {item.clip_idx} decode")
                if release_cache and use_cuda:
                    torch.cuda.empty_cache()

                if use_cuda:
                    t_end.record(torch.cuda.current_stream(device=device))
                    item.timings["gpu"] = _event_elapsed_seconds(t_start, t_end)
                else:
                    item.timings["gpu"] = time.perf_counter() - t0

                # Frames past the end of the input (padding to 4k + 1) are not written.
                keep = max(0, min(out_n, source_frames - emitted))
                emitted += out_n
                if verbose:
                    fps = keep / item.timings["gpu"] if item.timings["gpu"] > 0 else 0.0
                    # One write per line: other threads print too.
                    print_line(f"  [gpu] {spec.ctype.value:6s} clip {item.clip_idx}: "
                               f"out={keep}f time={item.timings['gpu']:.3f}s gpu_fps={fps:.2f}")

                if not _put(q_write, item, stop_event):
                    return

            _put(q_write, _stop_item(), stop_event)
        except BaseException as e:
            record_error("gpu", e)

    def writer_worker():
        last = clock[0]
        try:
            while True:
                item = _get(q_write, stop_event)
                if item is None or item.stop:
                    break
                if item.d2h_event is not None:
                    item.d2h_event.synchronize()

                video = item.rgb_out_cpu
                remaining = source_frames - frames_state["next_idx"]
                if video is not None and video.shape[1] > remaining:
                    video = video[:, :max(0, remaining)]

                n_written = n_consumed = 0
                if video is not None and video.shape[1] > 0:
                    if png_save:
                        n_written, n_consumed = append_chunk_to_png_dir(
                            video, png_output_dir, start_idx=frames_state["next_idx"],
                            frame_names=png_frame_names, written_once=png_written_once)
                    else:
                        for frame in iter_output_frames(video, encoder.high_bit_depth):
                            if stop_event.is_set():
                                return
                            writer.write(frame)  # waits while the encoder is behind
                            n_written += 1
                        n_consumed = n_written
                del video
                item.rgb_out_cpu = None

                frames_state["next_idx"] += n_consumed
                frames_state["saved"] += n_written
                if on_clip is not None:
                    now = time.perf_counter()
                    on_clip(item.clip_idx, n_consumed, frames_state["next_idx"], now - last)
                    last = now
        except BaseException as e:
            record_error("writer", e)

    threads = [
        threading.Thread(target=reader_worker, name="reader", daemon=True),
        threading.Thread(target=h2d_worker, name="h2d", daemon=True),
        threading.Thread(target=gpu_worker, name="gpu", daemon=True),
        threading.Thread(target=writer_worker, name="writer", daemon=True),
    ]
    writer = None
    with contextlib.ExitStack() as stack:
        if not png_save:
            encoder = (encoder or VideoEncoder()).for_size(out_h, out_w)
            # Leaving the block without finish() (an error, a cancel) removes the
            # temporary file.
            writer = stack.enter_context(
                VideoWriter(final_output_path, source_fps, encoder, prefix=".swiftvr-"))
            if on_temporary is not None:
                on_temporary(writer.temporary)
        t0 = time.perf_counter()
        clock = [t0]
        for th in threads:
            th.start()
        try:
            # Short timeouts keep the main thread responsive to Ctrl+C (Windows).
            while any(th.is_alive() for th in threads):
                for th in threads:
                    th.join(timeout=0.1)
                if stop_event.is_set():
                    # A stage failed: give the others a moment to leave (a long GPU
                    # call cannot be interrupted); the threads are daemons.
                    deadline = time.perf_counter() + 30.0
                    while any(th.is_alive() for th in threads) and time.perf_counter() < deadline:
                        for th in threads:
                            th.join(timeout=0.1)
                    break
        except BaseException:
            stop_event.set()
            raise

        if stage_errors:
            name, exc = stage_errors[0]
            print_line(f"[error] pipeline stage '{name}' failed", sys.stderr)
            raise exc
        if writer is not None:
            # What the encoder still holds; then the file is moved into place
            # (over an existing one, as the original release wrote it).
            writer.finish(overwrite=True)
    wall_time = time.perf_counter() - t0

    written = frames_state["saved"] if png_save else frames_state["next_idx"]
    return written, wall_time
