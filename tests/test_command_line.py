"""scripts/inference.py the way a front end runs it: a process of its own with --progress-json, and
"cancel" on stdin. Only the models are stand-ins (the frames come out as they went in, enlarged):
the reading, the clips, the encoders, the progress lines, the errors and the clean-up are the real
ones. No checkpoint and no GPU needed. Added in this fork (2026-12-25).

All the runs go on at the same time (setUpClass); each test looks at one of them.
"""

import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import av
import numpy as np
from PIL import Image

from swiftvr.media import InputInfo, size_for_height

ROOT = Path(__file__).resolve().parents[1]
RATE = Fraction(24000, 1001)


def color(number):
    """Each frame has one color, which tells its number."""
    return 40 + 4 * number, 200 - 3 * number, 90


def make_video(path, frames, size=(64, 48), aspect=None, noise=False):
    rng = np.random.default_rng(0)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=RATE)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = *size, "yuv420p"
        if aspect is not None:
            codec.sample_aspect_ratio = aspect
        for number in range(frames):
            rgb = np.empty((size[1], size[0], 3), np.uint8)
            rgb[:] = rng.integers(0, 256, rgb.shape) if noise else color(number)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
        container.mux(stream.encode(None))
    return path


def make_images(folder, frames, size=(20, 12)):
    folder.mkdir()
    for number in range(frames):
        Image.new("RGB", size, color(number)).save(folder / f"{number:03d}.png")
    return folder


def wrong_colors(means):
    """The (number, color) of the frames that are not the input's frame of that number."""
    return [(number, np.round(mean)) for number, mean in enumerate(means)
            if np.abs(np.subtract(mean, color(number))).max() > 3]


def bt709_mean(frame):
    """The mean color of a limited range BT.709 frame."""
    y, u, v = (plane.mean() - zero for plane, zero in zip(
        frame.reformat(format="yuv444p").to_ndarray(), (16, 128, 128)))
    return 1.1644 * y + 1.7927 * v, 1.1644 * y - 0.2132 * u - 0.5329 * v, 1.1644 * y + 2.1124 * u


def run(folder, name, source, *options, output="out.mp4", stand_ins="{}", cancel=None):
    """One run with a folder of its own. ``cancel``: "at once", or a function of each progress
    event that says when. Returns the exit code, the events, the lines of stderr, what is left in
    the folder, and the seconds from the cancel to the end."""
    place = folder / "runs" / name
    place.mkdir(parents=True)
    launch = [ROOT / "scripts/inference.py"] if stand_ins is None else [__file__, "--stand-ins", stand_ins]
    process = subprocess.Popen(
        [sys.executable, "-B", "-u", *map(str, launch), "--progress-json", "--input", str(source), "--output",
         str(place / output), "--checkpoint", str(folder / "checkpoint"), "--device", "cpu", *options],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
        env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUTF8": "1"})
    result = SimpleNamespace(events=[], errors=[], output=place / output, stopped_in=None)
    asked = []

    def ask_to_stop():
        asked.append(time.perf_counter())
        process.stdin.write("cancel\n")
        process.stdin.flush()

    if cancel == "at once":
        ask_to_stop()
    errors = threading.Thread(target=lambda: result.errors.extend(line.rstrip() for line in process.stderr))
    errors.start()
    guard = threading.Timer(40, process.kill)
    guard.start()
    for line in process.stdout:
        if line.startswith("@@progress "):
            result.events.append(json.loads(line.split(" ", 1)[1]))
            if callable(cancel) and not asked and cancel(result.events[-1]):
                ask_to_stop()
    result.code = process.wait()
    if asked:
        result.stopped_in = time.perf_counter() - asked[0]
    guard.cancel()
    errors.join()
    process.stdin.close()
    process.stdout.close()
    process.stderr.close()
    result.files = sorted(path.name for path in place.iterdir())
    result.clips = [event for event in result.events if event["event"] == "chunk"]
    return result


def after_clip(index, seconds=0.0):
    def now(event):
        reached = event["event"] == "chunk" and event["index"] == index
        time.sleep(seconds if reached else 0)
        return reached

    return now


class RunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = folder = Path(folder.name)
        checkpoint = folder / "checkpoint"
        (checkpoint / "transformer").mkdir(parents=True)
        for name in ("reae.safetensors", "prompt_embedding.safetensors"):
            (checkpoint / name).touch()
        plain = make_video(folder / "plain.mkv", 40)
        wide = make_video(folder / "wide.mkv", 30, aspect=Fraction(4, 3))
        noise = make_video(folder / "noise.mkv", 29, size=(480, 270), noise=True)
        images = make_images(folder / "images", 6)
        x264 = ("--video-codec", "libx264")  # libx265 warns of pictures this small, after the last line
        jobs = {
            "nothing_given": dict(source=plain),
            "height_and_10_bits": dict(source=wide, output="out.mov", options=(
                "--height", "100", "--clip-len", "8", "--video-pix-fmt", "yuv420p10le")),
            "images": dict(source=images, output="png", options=("--png", "--upscale", "2")),
            # Before PyTorch is imported, which takes seconds: the real program, which gets no further.
            "cancel_at_once": dict(source=plain, stand_ins=None, cancel="at once"),
            "cancel_while_running": dict(source=plain, options=("--clip-len", "8", *x264), cancel=after_clip(1),
                                         stand_ins='{"frame_seconds": 0.05}'),
            # SVT-AV1 has every frame by then and is busy with them for many seconds.
            "cancel_while_encoding": dict(source=noise, cancel=after_clip(1, seconds=1), options=(
                "--upscale", "1", "--video-codec", "libsvtav1", "--video-preset", "0")),
            # The other stages are waiting by then: the reader with full queues, the writer for a clip.
            "failure": dict(source=plain, stand_ins='{"frame_seconds": 0.1, "fail_at": 12}',
                            options=("--clip-len", "4", "--queue-size", "1", *x264)),
        }
        pool = ThreadPoolExecutor(len(jobs))
        cls.addClassCleanup(pool.shutdown)
        cls.runs = {name: pool.submit(run, folder, name, job.pop("source"), *job.pop("options", ()), **job)
                    for name, job in jobs.items()}

    def check_finished(self, result, clips):
        self.assertEqual(result.code, 0, result.errors)
        self.assertEqual([event["event"] for event in result.events],
                         ["start", *["temporary"] * (result.output.suffix != ""), *["chunk"] * len(clips), "done"])
        self.assertEqual([(clip["index"], clip["frames"], clip["produced"]) for clip in result.clips],
                         [(i, count, sum(clips[:i + 1])) for i, count in enumerate(clips)])
        self.assertEqual({(event["total_frames"], event["total_exact"]) for event in result.events
                          if "total_frames" in event}, {(sum(clips), True)})
        self.assertEqual(result.files, [result.output.name])

    def check_video(self, path, *facts):
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            means = [bt709_mean(frame) for frame in container.decode(stream)]
            codec = stream.codec_context
            self.assertEqual((len(means), codec.width, codec.height, codec.name, codec.pix_fmt), facts)
            self.assertEqual((codec.colorspace, codec.color_range), (1, 1))  # BT.709, limited
            self.assertEqual(stream.average_rate, RATE)
        self.assertEqual(wrong_colors(means), [])

    def check_canceled(self, result):
        self.assertEqual((result.code, result.files), (130, []), result.errors)
        self.assertEqual(result.errors[-1], "Canceled")
        self.assertNotIn("done", [event["event"] for event in result.events])
        self.assertLess(result.stopped_in, 8)

    def test_nothing_given(self):
        result = self.runs["nothing_given"].result()
        self.check_finished(result, [25, 15])  # 1 frame of padding to 4k + 1 is not written
        self.check_video(result.output, 40, 256, 192, "hevc", "yuv420p")

    def test_height_and_10_bits(self):
        result = self.runs["height_and_10_bits"].result()
        self.check_finished(result, [9, 8, 8, 5])
        self.check_video(result.output, 30, 178, 100, "hevc", "yuv420p10le")  # 64 * 4/3 wide: 177.8

    def test_images(self):
        result = self.runs["images"].result()
        self.check_finished(result, [6])
        frames = [Image.open(path) for path in sorted(result.output.iterdir())]
        self.assertEqual([frame.size for frame in frames], [(40, 24)] * 6)
        self.assertEqual(wrong_colors([np.asarray(frame).mean((0, 1)) for frame in frames]), [])

    def test_cancel(self):
        for name in ("cancel_at_once", "cancel_while_running", "cancel_while_encoding"):
            with self.subTest(name):
                self.check_canceled(self.runs[name].result())

    def test_failure(self):
        result = self.runs["failure"].result()
        self.assertEqual((result.code, result.files), (1, []))
        self.assertEqual(result.errors[-1], "RuntimeError: the model broke")


class SettingsTest(unittest.TestCase):
    def test_size_for_height(self):
        for width, height, aspect, wanted, expected in (
                (480, 270, 1, 2160, (3840, 2160)), (720, 480, Fraction(32, 27), 1080, (1920, 1080)),
                (64, 48, 1, 1001, (1334, 1001)), (1, 1000, 1, 10, (2, 10))):  # 1334.67: even; at least 2
            info = InputInfo(10, height, width, Fraction(30), Fraction(aspect))
            self.assertEqual(size_for_height(info, wanted), expected)

    def test_refused_before_loading(self):
        """In a process that has not imported PyTorch: these settings must end the run before it is."""
        result = subprocess.run([sys.executable, "-B", __file__, "--refused"], capture_output=True, text=True,
                                encoding="utf-8", env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUTF8": "1"})
        self.assertEqual((result.stdout, result.returncode), ("", 0), result.stderr)


def inference_script():
    spec = importlib.util.spec_from_file_location("inference_script", ROOT / "scripts/inference.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def print_wrongly_refused():
    script = inference_script()
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        video, checkpoint = make_video(folder / "in.mkv", 2), folder / "checkpoint"
        (checkpoint / "transformer").mkdir(parents=True)
        for name in ("reae.safetensors", "prompt_embedding.safetensors"):
            (checkpoint / name).touch()
        for options, code, reason in (  # the reason in the last line of stderr
                ("--height 0", 2, "--height must be >= 1"),
                ("--height 1080 --resolution 1920x1080", 2, "not allowed with argument"),
                ("--resolution 1920", 2, "must be WxH"),
                ("--clip-len 6", 2, "must be a multiple of 4"),
                ("--fps 0", 2, "must be a positive number"),
                ("--dit-offload-blocks 31", 2, "must be from 0 to 30"),
                ("--dit-linear int8 --dit-offload-blocks 10", 2, "cannot be used with --dit-linear int8"),
                ("--dit-linear int8 --torch_compile", 2, "cannot be used with --dit-linear int8"),
                ("--dit-linear int8 --device cpu", 2, "needs a CUDA --device"),
                ("--dit-linear int8", 2, "needs Triton"),  # not found, see below
                ("--checkpoint none", 1, "checkpoint not found"),
                ("--input none.mkv", 1, "Input not found"),
                (f"--output {video.as_posix()}", 1, "must differ"),
                ("--output out.mov --video-codec ffv1", 1, "ffv1"),
                ("--video-codec ffv1 --video-preset slow", 1, "is not for ffv1"),
                ("--x265-params nonsense=1", 1, "does not accept its options")):
            argv = ["--input", str(video), "--output", str(folder / "out.mkv"), "--checkpoint", str(checkpoint),
                    *options.split()]
            ended, errors = 0, io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(errors), \
                    mock.patch.object(script.importlib.util, "find_spec", return_value=None):
                try:
                    script.run(script.main, script.parse_args(argv), False)
                except SystemExit as end:
                    ended = end.code
            last = errors.getvalue().strip().splitlines()[-1:]
            if ended != code or reason not in "".join(last):
                print(f"{options}: exit code {ended}, {last}")
            if "torch" in sys.modules:
                sys.exit(f"{options}: PyTorch was imported")


def run_with_stand_ins(frame_seconds=0.0, fail_at=0):
    """inference.py with the rest of sys.argv, and stand-ins for the models."""
    script = inference_script()
    args = script.parse_args(sys.argv[3:])
    import torch

    from swiftvr.pipeline import SwiftVRPipeline

    class Autoencoder:
        """A latent holds 4 frames as its channels. As with the real one, the decoded frames come
        3 frames late: the first 3 are not of the video."""

        model = SimpleNamespace(frames_to_trim=3)

        def reset(self):
            self.pending, self.late, self.decoded = [], None, 0

        def encode_frames(self, x, budget=None):
            self.pending.extend(x[0])
            whole = len(self.pending) // 4 * 4
            latents = [torch.cat(self.pending[i:i + 4]) for i in range(0, whole, 4)]
            del self.pending[:whole]
            return torch.stack(latents).unsqueeze(0) if latents else None

        def iter_decode_fixed(self, z, spec, budget=None):
            for latent in z[0]:
                frames = latent.unflatten(0, (4, 3))
                before = frames.new_zeros(3, *frames.shape[1:]) if self.late is None else self.late
                frames, self.late = torch.cat([before, frames[:1]]), frames[1:]
                time.sleep(4 * frame_seconds)
                self.decoded += 4
                if 0 < fail_at <= self.decoded:
                    raise RuntimeError("the model broke\nand a second line")
                if self.decoded == 4:
                    frames = frames[self.model.frames_to_trim:]
                yield frames.unsqueeze(0)

    class Transformer:
        def reset(self):
            pass

        def denoise(self, z, prompt):
            return z

        def denoise_last_chunk(self, z, *others):
            return z

    def from_pretrained(checkpoint, **options):
        pipe = SwiftVRPipeline.__new__(SwiftVRPipeline)
        pipe.reae, pipe.transformer = SimpleNamespace(set_decoder_fusion=lambda enabled: None), object()
        pipe.tae_stream, pipe.dit_stream, pipe.prompt_emb = Autoencoder(), Transformer(), None
        pipe.device, pipe.dtype = torch.device("cpu"), torch.float32
        pipe.upscale_mode, pipe._prepared = "bilinear", True
        return pipe

    SwiftVRPipeline.from_pretrained = from_pretrained
    script.run(script.main, args, args.progress_json)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stand-ins"]:
        run_with_stand_ins(**json.loads(sys.argv[2]))
    elif sys.argv[1:2] == ["--refused"]:
        print_wrongly_refused()
    else:
        unittest.main()
