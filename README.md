# SwiftVR (16 GB GPU fork)

A fork of [SwiftVR](https://github.com/H-oliday/SwiftVR) — one-step generative
streaming real-time video restoration — changed to run with its default settings
on a 16 GB GPU and to be used as a task of a video processing queue.

**The original README (paper, results, model zoo, citation, license) is in
[docs/README_ORIGINAL.md](docs/README_ORIGINAL.md).**

## Changes from the original

* **Fits 16 GB GPUs.** With the default settings, 1080p and 4K output run on an
  RTX 4070 Ti SUPER (16 GB). The arithmetic is unchanged:
  * The autoencoder (ReAE) encodes / decodes a few frames at a time within a
    work-memory budget (`--vae-budget`), carrying its causal state, and runs its
    per-frame upsampling layers in horizontal bands.
  * Above 1080p, the DiT blocks run their per-token parts (norms, modulation,
    projections, RoPE, cross-attention, FFN, output head) 2048 tokens at a time
    and the windowed attention a group of windows at a time
    (`--dit-token-chunk`). The result is bit-identical to the unchunked path.
  * Above 1080p, 10 of the 30 DiT blocks stay in pinned CPU memory and each is
    copied to a shared GPU buffer just before it runs, overlapped with the
    blocks in between (`--dit-offload-blocks`): 2.7 GiB less VRAM, room for a
    hardware encoder at 4K, at the same speed and bit-identical.
  * `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` by default (an explicit
    setting in the environment wins).
* **Faster, with the same output.** The changes below keep the computation;
  run deterministically (cuDNN autotuning off), the output is bit-identical to
  the version before them:
  * Startup is about 8 s shorter. The model no longer imports diffusers (the few
    parts of it the model uses are in `swiftvr/models/transformer.py`), and the
    transformer's weights are read straight into GPU memory, converted to
    bfloat16 there (`swiftvr/weights.py`).
  * The first clip is about 3 s shorter: cuDNN autotuning, which timed every
    convolution shape once, is used only for the decoder's temporal convolution,
    the one layer where cuDNN's heuristics pick a slow kernel.
  * The DiT is about 10% faster at 1080p (3% at 4K): bfloat16 layer norms no
    longer go through float32 copies (the result is the same to the bit), and
    the token sequence is contiguous.
* **Faster options that change the output slightly** (off by default):
  * `--dit-linear int8`: the DiT blocks' linear layers in INT8 (weights per output
    channel, activations per token, Triton kernels adapted from the ReCaVSR fork;
    the modulated layer norms in front of them run inside the quantizing kernel).
    The DiT is about twice as fast, and its weights take 5.4 GiB instead of
    9.4 GiB, so no blocks need to stay in CPU memory at 4K.
  * `--decoder-fusion`: the decoder's temporal upsampling (nearest neighbour, then a
    3×1×1 convolution) as one 1×1 convolution with the taps summed in float32: the
    same formula, decoding 20–35% faster, and no cuDNN autotuning (the same output
    every run); the output differs by rounding, a little closer to a float32
    decode than the original's.
  * Together, clips are about 45% faster at 1080p and 43% at 4K (table below).
    Against the default output: PSNR 44–50 dB. Against the originals of four
    1080p clips reduced to a quarter: PSNR within 0.05 dB of the default's.
* **Errors end the run.** An exception in any pipeline thread (reader, H2D, GPU,
  writer) is re-raised in the main thread and the process exits with code 1,
  instead of blocking on a full queue with the GPU memory held.
* **The weights are read, not memory-mapped.** `swiftvr/weights.py` reads the
  checkpoints a few threads at a time. On Windows, safetensors' memory map
  needed twice the transformer's size (37 GiB) of free system commit for a
  moment and crashed with an access violation when there was less. The
  transformer's weights go straight to the GPU, 8 MiB at a time per thread:
  loading uses under 1 GiB of RAM (it used 20 GiB).
* **Every frame is kept.** The end of the clip is padded to 4k + 1 frames with
  its last frame and the padding is not written (the original dropped up to 3
  frames). Image folders are read whole.
* **The size is kept.** The input is no longer cropped to a multiple of 8; the
  output is the input size times the scale. It is processed padded to a
  multiple of 32 by repeating the edge pixels (the original padded with zeros,
  which darkened the last rows / columns), then cropped.
* **Output encoders, and the right colors.** `--video-codec` chooses libx265 (the
  default: CRF 20, 8-bit 4:2:0, as the original wrote), libx264, libsvtav1,
  hevc_nvenc, h264_nvenc, av1_nvenc (RTX 40 and newer) or lossless ffv1, with
  `--video-preset`, `--video-quality`, `--video-tune`, `--video-pix-fmt` (10-bit
  too) and more; they replace `--quality`, `--save-format` and `--ffmpeg-preset`,
  and are the same as in the RelayVSR and ReCaVSR forks (`swiftvr/encoding.py`).
  The output can be .mp4, .mov or .mkv. Videos are read with PyAV in their own
  color matrix and range, and written as BT.709 limited range, tagged (the original
  read everything as BT.601 with decord and wrote untagged BT.601, which players
  show as BT.709 at HD sizes). The video is written to a temporary file next to the
  output, which replaces the output only when complete. The encoder is tried on a
  small frame before the model loads.
* **For a front end (Migaki):** `--progress-json` prints progress lines
  (`@@progress {json}`: start, temporary, chunk per clip, done) and stops with exit
  status 130 when `cancel` arrives on stdin, also right after the start (PyTorch is
  imported after the arguments, the input and the encoder are checked). An error
  whose message has several lines ends stderr with a one-line summary.
* **`--height`**: the output size from a height (such as 1080 or 2160), the width
  following the input's display aspect ratio, as in the RelayVSR and ReCaVSR forks.
* Up-to-date dependencies (Python 3.12+, PyTorch 2.16; diffusers is no longer
  needed), and tests for the above in `tests/`.

## Installation

Python 3.12 or newer (tested with 3.14.10) and an NVIDIA GPU. `--dit-linear int8`
needs Triton (triton-windows on Windows, in `requirements.txt`), which does not
work with Python 3.15 on Windows yet. For example with
[uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/qlmq/SwiftVR.git
cd SwiftVR

uv venv --python 3.14 .venv
# PyTorch with CUDA first (CUDA 13.2 builds):
uv pip install --python .venv/Scripts/python.exe torch==2.16.0 torchvision==0.29.2 \
  --index-url https://download.pytorch.org/whl/cu132
# Then the other dependencies:
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

(`.venv/bin/python` instead of `.venv/Scripts/python.exe` outside Windows.)

Download the weights into `checkpoints/` as described in the
[original README](docs/README_ORIGINAL.md#-model-zoo):

```bash
huggingface-cli download H-oliday/SwiftVR --local-dir checkpoints/
```

## Command line

Run from the repository folder with it on `PYTHONPATH` (or install it with
`pip install -e .`):

```bash
python scripts/inference.py \
  --input low_quality.mp4 \
  --output restored.mp4 \
  --checkpoint checkpoints/ \
  --upscale 4
```

The output is `--output` when it ends with .mp4, .mov or .mkv, else
`<input name>.mp4` in that folder. `--png` writes a PNG sequence instead of a
video. `python scripts/inference.py --help` lists all options.

The output size is the input's times `--upscale` (default 4), or `--resolution WxH`,
or `--height H` (the width follows the input's display aspect ratio, rounded to an
even number).

Faster, with a slightly different output (both off by default):

* `--dit-linear int8`: INT8 linear layers in the DiT. Needs CUDA and Triton; not
  with `--dit-offload-blocks` or `--torch_compile`. The first run compiles the
  kernels (about 5 s more for the first clip), then Triton's cache has them.
* `--decoder-fusion`: the decoder's temporal upsampling as one convolution.

Output encoding (the same options as the RelayVSR and ReCaVSR forks):

* `--video-codec` (default libx265), `--video-preset`, `--video-quality` (CRF, or
  CQ for NVENC; lower is better), `--video-tune`, `--video-pix-fmt` (for example
  yuv420p10le), `--video-threads`.
* `--x265-params`, `--x264-params`, `--svtav1-params` (`key=value:...`) and
  `--nvenc-options` (`-name value ...`) for the encoder's own settings.

Memory options (they do not change the result):

* `--vae-budget MiB` (default 256): work memory of the autoencoder per step.
  `0` encodes / decodes whole chunks at once, as the original did (needs much
  more VRAM at high resolutions).
* `--dit-token-chunk N` (default: 2048 above 1080p, else off): run the per-token
  parts of each DiT block N tokens at a time. `0` = off.
* `--dit-offload-blocks N` (default: 10 above 1080p, else 0): keep N of the 30
  DiT blocks in CPU memory (about 0.31 GiB less VRAM each, less one shared
  block-sized GPU buffer, two above 15 blocks; 0.31 GiB of RAM each). `0` = off.

Environment variables: `SWIFTVR_DEBUG_MEM=1` prints the CUDA memory peak of the
encode, DiT and decode steps of each clip.

## Memory and speed

RTX 4070 Ti SUPER (16 GB), `--upscale 4`, `--clip-len 24`, bfloat16, PyTorch SDPA;
"INT8 + fusion" is `--dit-linear int8 --decoder-fusion`:

| Output | Settings | Steady speed (GPU, 24-frame clips) | PyTorch peak (allocated / reserved) | VRAM of the process (nvidia-smi) |
| --- | --- | --- | --- | --- |
| 1920×1080 (from 480×270) | default | ≈2.33 s per clip ≈ 10.3 FPS | 10.6 / 11.2 GiB | ≈11.1 GiB |
| 1920×1080 (from 480×270) | INT8 + fusion | ≈1.29 s per clip ≈ 18.6 FPS | 6.4 / 7.5 GiB | ≈9.8 GiB (while loading) |
| 3840×2160 (from 960×540) | default | ≈9.6 s per clip ≈ 2.5 FPS | 9.7 / 10.5 GiB | ≈10.7 GiB |
| 3840×2160 (from 960×540) | INT8 + fusion | ≈5.5 s per clip ≈ 4.3 FPS | 8.2 / 9.6 GiB | ≈9.8 GiB |

The first clip is slower (about 3.7 s at 1080p and 12.3 s at 4K by default, 2.0 s
and 7.0 s with INT8 + fusion), and starting (imports and loading the model) takes
about 6 s. From start to finish, a 95-frame 1080p clip takes about 21 s by default
(35 s before the speed-ups) and 16 s with INT8 + fusion, a 61-frame 4K clip about
44 s (60 s) and 30 s.

## Tests

```bash
PYTHONPATH=. python -m unittest discover -s tests
```

No weights needed; about 10 seconds. `tests/test_command_line.py` runs
`scripts/inference.py` with stand-ins for the models, `tests/test_models.py` the
parts of the models with tiny random weights (what needs CUDA or Triton is skipped
without it).

## License

Same as the original: the source code is under the Apache License 2.0 (see
[LICENSE](LICENSE)); the model weights are distributed separately and are
subject to their own license (SwiftVR Research License; commercial use needs
prior written authorization from the SwiftVR authors). See the
[license section of the original README](docs/README_ORIGINAL.md#-license).
