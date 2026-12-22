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
  * `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` by default (an explicit
    setting in the environment wins).
* **Errors end the run.** An exception in any pipeline thread (reader, H2D, GPU,
  writer) is re-raised in the main thread and the process exits with code 1,
  instead of blocking on a full queue with the GPU memory held.
* **Every frame is kept.** The end of the clip is padded to 4k + 1 frames with
  its last frame and the padding is not written (the original dropped up to 3
  frames). Image folders are read whole.
* **The size is kept.** The input is no longer cropped to a multiple of 8; the
  output is the input size times the scale. It is processed padded to a
  multiple of 32 by repeating the edge pixels (the original padded with zeros,
  which darkened the last rows / columns), then cropped.
* Up-to-date dependencies (Python 3.12+, PyTorch 2.16), and CPU tests for the
  above in `tests/test_streaming.py`.

## Installation

Python 3.12 or newer (tested with 3.15.2) and an NVIDIA GPU. For example with
[uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/qlmq/SwiftVR.git
cd SwiftVR

uv venv --python 3.15 .venv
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

`--png` writes a PNG sequence instead of an mp4. `python scripts/inference.py
--help` lists all options.

Memory options (they do not change the result):

* `--vae-budget MiB` (default 256): work memory of the autoencoder per step.
  `0` encodes / decodes whole chunks at once, as the original did (needs much
  more VRAM at high resolutions).
* `--dit-token-chunk N` (default: 2048 above 1080p, else off): run the per-token
  parts of each DiT block N tokens at a time. `0` = off.

Environment variables: `SWIFTVR_DEBUG_MEM=1` prints the CUDA memory peak of the
encode, DiT and decode steps of each clip.

## Memory and speed

RTX 4070 Ti SUPER (16 GB), default settings (`--upscale 4`, `--clip-len 24`,
bfloat16, PyTorch SDPA):

| Output | Steady speed (GPU, 24-frame clips) | VRAM of the process (nvidia-smi) |
| --- | --- | --- |
| 1920×1080 (from 480×270) | ≈2.4 s per clip ≈ 9.9 FPS | ≈11.5 GiB |
| 3840×2160 (from 960×540) | ≈9.9 s per clip ≈ 2.4 FPS | ≈13.2 GiB |

The first clip is slower (cuDNN autotuning), and loading the model takes about
12 s.

## Tests

```bash
PYTHONPATH=. python -m unittest discover -s tests
```

CPU only; no weights needed.

## License

Same as the original: the source code is under the Apache License 2.0 (see
[LICENSE](LICENSE)); the model weights are distributed separately and are
subject to their own license (SwiftVR Research License; commercial use needs
prior written authorization from the SwiftVR authors). See the
[license section of the original README](docs/README_ORIGINAL.md#-license).
