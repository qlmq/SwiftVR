"""High-level SwiftVR pipeline.

    from swiftvr import SwiftVRPipeline

    pipe = SwiftVRPipeline.from_pretrained("checkpoints/").to("cuda", dtype="bfloat16")
    pipe.restore_video("low_quality.mp4", "restored.mp4", resolution=(1920, 1080))

The pipeline wraps the autoencoder, the one-step DiT and an empty text prompt
embedding, and exposes both an offline whole-file API (``restore_video``) and a
causal chunk-by-chunk API (``stream``).
"""

import os
from pathlib import Path
from typing import Optional, Tuple

import torch

from .models import ReAE, WanTransformer3DModel
from .weights import load_safetensors
from .streaming import StreamingTAE, StreamingDiT
from .io import (
    get_video_info,
    probe_input,
    padded_4k_plus_1_count,
    selected_output_frame_names,
    preprocess_clip_uint8,
    crop_spatial_padding_ntchw,
    VIDEO_EXTS,
)
from .runner import run_pipeline, enable_max_fps_runtime


_DTYPES = {"float16": torch.float16, "fp16": torch.float16,
           "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
           "float32": torch.float32, "fp32": torch.float32}


def _as_dtype(dtype) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    key = str(dtype).lower()
    if key not in _DTYPES:
        raise ValueError(f"Unsupported dtype {dtype!r}. Choose float16 / bfloat16 / float32.")
    return _DTYPES[key]


def _aligned_pad(size: int, multiple: int = 32) -> int:
    return (multiple - size % multiple) % multiple


# Work memory of the autoencoder per step (see ``StreamingTAE``). The arithmetic
# does not depend on it; smaller values only split the work more finely.
DEFAULT_VAE_BUDGET_MB = 256
# Sequences longer than this many tokens (above 1080p) run the per-token parts of
# the DiT blocks in chunks of DIT_TOKEN_CHUNK tokens. With 2048 the cuBLAS kernels
# are the same as for the whole sequence (checked at 1080p and 4K on an RTX 4070
# Ti SUPER), so the result is bit-identical; it is also the fastest.
DIT_CHUNK_ABOVE_TOKENS = 16384
DIT_TOKEN_CHUNK = 2048
# Above 1080p, this many of the 30 DiT blocks also stay in pinned CPU memory and
# are copied to the GPU just before they run (``models.offload``): 2.7 GiB less
# VRAM (room for a hardware encoder at 4K on a 16 GB card), the same result, and
# no measurable slowdown (the copies overlap the other blocks). 3.1 GiB of RAM.
DIT_OFFLOAD_BLOCKS = 10


class SwiftVRPipeline:
    def __init__(self, reae, transformer, prompt_emb, upscale_mode: str = "bilinear"):
        self.reae = reae
        self.transformer = transformer
        self.prompt_emb = prompt_emb
        self.upscale_mode = upscale_mode

        self.tae_stream = StreamingTAE(reae)
        self.dit_stream = StreamingDiT(transformer, overlap=0)

        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self._prepared = False

    # ------------------------------------------------------------------ #
    # Construction                                                       #
    # ------------------------------------------------------------------ #

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_dir,
        *,
        reae_filename: str = "reae.safetensors",
        transformer_subfolder: str = "transformer",
        prompt_embedding_filename: str = "prompt_embedding.safetensors",
        upscale_mode: str = "bilinear",
        device=None,
        dtype=None,
        attention_backend: str = "auto",
        torch_compile: bool = False,
    ) -> "SwiftVRPipeline":
        """Load the models; with ``device`` or ``dtype``, also ``to(device, dtype,
        attention_backend=..., torch_compile=...)``. On CUDA the transformer's
        weights go straight to the GPU in ``dtype`` while they are read (about
        4 s instead of 8 s for loading, then converting and copying them)."""
        root = Path(checkpoint_dir)

        reae = ReAE(str(root / reae_filename))
        # The weights are read without a memory map (see ``weights``): safetensors'
        # map crashed the load on Windows when the system commit ran short.
        load_device = torch.device(device) if device is not None else None
        direct = load_device is not None and load_device.type == "cuda"
        transformer = WanTransformer3DModel.from_pretrained(
            str(root), subfolder=transformer_subfolder,
            device=load_device if direct else None,
            torch_dtype=_as_dtype(dtype or "float32") if direct else None,
            pack_projections=direct)
        prompt_emb = load_safetensors(root / prompt_embedding_filename)["prompt_emb"][0]

        pipe = cls(reae, transformer, prompt_emb, upscale_mode=upscale_mode)
        if device is not None or dtype is not None:
            pipe.to(device or "cpu", dtype=dtype or "float32",
                    attention_backend=attention_backend, torch_compile=torch_compile)
        return pipe

    def to(self, device=None, dtype=None, *, attention_backend="auto", torch_compile=False):
        """Move the models to ``device``/``dtype`` and prepare them for inference
        (fused projections + shifted-window self-attention, once)."""
        int8 = getattr(self.transformer, "linear_int8", False)
        if int8 and ((device is not None and torch.device(device) != self.device)
                     or (dtype is not None and _as_dtype(dtype) != self.dtype)):
            raise ValueError("The DiT has INT8 linear layers: it cannot be moved or cast.")
        if device is not None:
            self.device = torch.device(device)
        if dtype is not None:
            self.dtype = _as_dtype(dtype)

        self.reae.to(self.device, self.dtype).eval()
        # Offloaded blocks share GPU buffers: put them back before moving.
        if getattr(self.transformer, "block_offload", 0):
            self.transformer.set_block_offload(0)

        enable_max_fps_runtime(allow_tf32=True)
        # Pack the projections (done already when the model was loaded straight
        # to the GPU), then move it: the packed values are the same either way.
        if not self._prepared and hasattr(self.transformer, "prepare_for_inference"):
            self.transformer.prepare_for_inference(
                attention_backend=attention_backend,
                use_torch_compile=torch_compile,
                compile_mode="default")
            self._prepared = True
        if not int8:  # already there; a cast would also turn its FP32 scales to bf16
            self.transformer.to(self.device, self.dtype)
        self.transformer.eval()
        return self

    def set_dit_linear(self, kind: str = "bf16"):
        """``"int8"``: the DiT blocks' linear layers in INT8 (``WanTransformer3DModel.
        set_linear_int8``; after ``to`` on CUDA, needs Triton): about twice as fast and
        4 GiB less VRAM, the output changes slightly, and no blocks are kept in CPU
        memory. ``"bf16"``: the model's own layers (the default; cannot undo int8)."""
        if kind == "int8":
            if self.device.type != "cuda":
                raise ValueError("INT8 linear layers need the pipeline on CUDA.")
            self.transformer.set_linear_int8()
        elif kind != "bf16":
            raise ValueError(f"Unknown DiT linear layers {kind!r} (bf16 or int8).")
        elif getattr(self.transformer, "linear_int8", False):
            raise ValueError("The DiT's INT8 linear layers cannot be undone.")
        return self

    def set_decoder_fusion(self, enabled: bool = True):
        """Fused time upsampling in the ReAE decoder (``ReAE.set_decoder_fusion``):
        faster decoding, the output differs by rounding."""
        self.reae.set_decoder_fusion(enabled)
        return self

    # ------------------------------------------------------------------ #
    # Helpers                                                            #
    # ------------------------------------------------------------------ #

    def _target_size(self, lq_h, lq_w, resolution, upscale):
        if resolution is not None:
            out_w, out_h = int(resolution[0]), int(resolution[1])
        else:
            out_h, out_w = lq_h * upscale, lq_w * upscale
        return out_h, out_w, _aligned_pad(out_h), _aligned_pad(out_w)

    @staticmethod
    def _resolve_output(input_path: Path, output_path: Path, png_save: bool):
        if png_save:
            output_path.mkdir(parents=True, exist_ok=True)
            return output_path / f"{input_path.stem}.mp4", output_path
        if output_path.suffix.lower() in VIDEO_EXTS:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            return output_path, output_path.parent
        output_path.mkdir(parents=True, exist_ok=True)
        return output_path / f"{input_path.stem}.mp4", output_path

    # ------------------------------------------------------------------ #
    # Offline (whole file)                                               #
    # ------------------------------------------------------------------ #

    @torch.inference_mode()
    def restore_video(
        self,
        input_path,
        output_path,
        *,
        resolution: Optional[Tuple[int, int]] = None,
        upscale: int = 4,
        clip_len: int = 24,
        dit_overlap: int = 0,
        fps=None,
        png_save: bool = False,
        encoder=None,
        queue_size: int = 3,
        verbose: bool = True,
        vae_budget_mb: Optional[int] = DEFAULT_VAE_BUDGET_MB,
        dit_token_chunk: Optional[int] = None,
        dit_offload_blocks: Optional[int] = None,
        info=None,
        on_temporary=None,
        on_clip=None,
    ) -> dict:
        """Restore a whole video file or image folder.

        ``resolution`` is the output ``(width, height)``; if omitted the output
        is the low-quality input upscaled by ``upscale``. ``clip_len`` must be a
        multiple of 4. Every input frame is restored and written.

        ``vae_budget_mb`` bounds the autoencoder's work memory per step (0 or None:
        whole chunks at once, as in the original release). ``dit_token_chunk`` runs
        the per-token parts of the DiT blocks that many tokens at a time (None:
        automatic, only above 1080p; 0: never). ``dit_offload_blocks`` keeps that
        many DiT blocks in CPU memory, copied to the GPU as they run (None:
        automatic, DIT_OFFLOAD_BLOCKS above 1080p on CUDA without INT8 linear layers
        (``set_dit_linear``); 0: never). Neither changes the result.

        The video is encoded with ``encoder`` (an ``encoding.VideoEncoder``; None: its
        defaults, libx265 CRF 20 8-bit 4:2:0 as the original command line; the
        original ``quality``, ``save_format`` and ``ffmpeg_preset`` arguments are
        gone) at the input's frame rate, or ``fps`` (a number or a text such as
        30000/1001). ``info``: ``media.probe_input``'s result for this input, when
        already at hand. ``on_temporary`` and ``on_clip``: see ``run_pipeline``.
        """
        if clip_len % 4 != 0:
            raise ValueError(f"clip_len must be a multiple of 4, got {clip_len}")
        if not self._prepared:
            self.to()

        input_path = Path(input_path)
        output_path = Path(output_path)

        raw_total, lq_h, lq_w, src_fps = get_video_info(
            input_path, fallback_fps=fps or 30,
            info=info or probe_input(input_path, fps))
        if raw_total <= 0:
            raise ValueError(f"No frames in {input_path}")
        total_frames = padded_4k_plus_1_count(raw_total)

        out_h, out_w, pad_h, pad_w = self._target_size(lq_h, lq_w, resolution, upscale)
        tokens = (clip_len // 4 + 1) * ((out_h + pad_h) // 32) * ((out_w + pad_w) // 32)
        above_1080p = tokens > DIT_CHUNK_ABOVE_TOKENS
        if dit_token_chunk is None:
            dit_token_chunk = DIT_TOKEN_CHUNK if above_1080p else 0
        if hasattr(self.transformer, "set_token_chunk"):
            self.transformer.set_token_chunk(dit_token_chunk or None)
        if dit_offload_blocks is None:
            dit_offload_blocks = (DIT_OFFLOAD_BLOCKS if above_1080p
                                  and not getattr(self.transformer, "linear_int8", False) else 0)
        if self.device.type != "cuda":
            dit_offload_blocks = 0
        if hasattr(self.transformer, "set_block_offload"):
            self.transformer.set_block_offload(dit_offload_blocks)
        if verbose:
            notes = []
            if total_frames != raw_total:
                notes.append(f"{total_frames - raw_total} padding frame(s) at the end, not written")
            print(f"[swiftvr] {raw_total} frames {lq_w}x{lq_h} -> {out_w}x{out_h}"
                  + (f" (processed as {out_w + pad_w}x{out_h + pad_h})" if pad_h or pad_w else "")
                  + (f"; {'; '.join(notes)}" if notes else ""), flush=True)
        final_video_path, png_output_dir = self._resolve_output(input_path, output_path, png_save)
        png_frame_names = (selected_output_frame_names(input_path)
                           if (png_save and input_path.is_dir()) else None)

        self.dit_stream.overlap = dit_overlap

        written, wall = run_pipeline(
            video_path=input_path,
            final_output_path=str(final_video_path),
            png_output_dir=str(png_output_dir),
            tae_stream=self.tae_stream,
            dit_stream=self.dit_stream,
            prompt_emb=self.prompt_emb,
            device=self.device,
            dtype=self.dtype,
            total_frames=total_frames,
            clip_len=clip_len,
            lq_h=lq_h, lq_w=lq_w,
            out_h=out_h, out_w=out_w, pad_h=pad_h, pad_w=pad_w,
            upscale_mode=self.upscale_mode,
            source_fps=src_fps,
            png_save=png_save,
            encoder=encoder,
            queue_size=queue_size,
            png_frame_names=png_frame_names,
            verbose=verbose,
            source_frames=raw_total,
            vae_budget=(int(vae_budget_mb) << 20) if vae_budget_mb else None,
            release_cache=(os.environ["SWIFTVR_RELEASE_CACHE"] not in ("", "0")
                           if "SWIFTVR_RELEASE_CACHE" in os.environ else bool(dit_token_chunk)),
            on_temporary=on_temporary,
            on_clip=on_clip,
        )
        return {"frames": written, "seconds": wall,
                "fps": (written / wall if wall > 0 else 0.0),
                "output": str(png_output_dir if png_save else final_video_path)}

    # ------------------------------------------------------------------ #
    # Streaming (chunk by chunk, causal)                                 #
    # ------------------------------------------------------------------ #

    def stream(self, *, clip_len: int = 24, resolution: Optional[Tuple[int, int]] = None,
               upscale: int = 4, dit_overlap: int = 1) -> "StreamSession":
        if clip_len % 4 != 0:
            raise ValueError(f"clip_len must be a multiple of 4, got {clip_len}")
        if not self._prepared:
            self.to()
        return StreamSession(self, clip_len=clip_len, resolution=resolution,
                             upscale=upscale, dit_overlap=dit_overlap)


class StreamSession:
    """Causal chunk-by-chunk session. Call ``step`` with each new clip of frames
    and ``flush`` once at the end. Output sizing is taken from ``resolution`` or
    inferred from the first clip via ``upscale``."""

    def __init__(self, pipe: SwiftVRPipeline, clip_len, resolution, upscale, dit_overlap):
        self.pipe = pipe
        self.clip_len = clip_len
        self.resolution = resolution
        self.upscale = upscale
        self._sizes = None

        pipe.tae_stream.reset()
        pipe.dit_stream.reset()
        pipe.dit_stream.overlap = dit_overlap

    def _ensure_sizes(self, lq_h, lq_w):
        if self._sizes is None:
            self._sizes = self.pipe._target_size(lq_h, lq_w, self.resolution, self.upscale)
        return self._sizes

    def _run_latents(self, z):
        z_bcfhw = z.permute(0, 2, 1, 3, 4).contiguous()
        den = self.pipe.dit_stream.denoise(z_bcfhw, self.pipe.prompt_emb)
        return den.permute(0, 2, 1, 3, 4).contiguous()

    @torch.inference_mode()
    def step(self, frames_uint8: torch.Tensor) -> Optional[torch.Tensor]:
        """``frames_uint8``: ``[T, H, W, 3]`` uint8. Returns ``[1, T', 3, H', W']``
        in [0, 1], or ``None`` if the frames were buffered (T not a multiple of 4)."""
        g = frames_uint8.to(self.pipe.device)
        out_h, out_w, pad_h, pad_w = self._ensure_sizes(g.shape[1], g.shape[2])
        clip = preprocess_clip_uint8(g, out_h, out_w, self.pipe.upscale_mode, pad_h, pad_w, self.pipe.dtype)

        z = self.pipe.tae_stream.encode_chunk(clip)
        if z is None:
            return None
        z_ntchw = self._run_latents(z)
        rgb = self.pipe.tae_stream.decode_chunk(z_ntchw)
        return crop_spatial_padding_ntchw(rgb, pad_h, pad_w)

    @torch.inference_mode()
    def flush(self) -> Optional[torch.Tensor]:
        z = self.pipe.tae_stream.flush_encoder()
        if z is None or self._sizes is None:
            return None
        _, _, pad_h, pad_w = self._sizes
        z_ntchw = self._run_latents(z)
        rgb = self.pipe.tae_stream.decode_chunk(z_ntchw)
        return crop_spatial_padding_ntchw(rgb, pad_h, pad_w)
