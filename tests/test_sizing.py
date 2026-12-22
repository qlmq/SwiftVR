"""The output size from --height, and the checks of the size arguments. CPU only;
no weights needed."""

import contextlib
import importlib.util
import io
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from swiftvr.media import InputInfo, probe_input, size_for_height

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "inference.py"


def _inference():
    spec = importlib.util.spec_from_file_location("swiftvr_inference_script", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SizeForHeightTest(unittest.TestCase):
    def test_sizes(self):
        cases = [
            ((480, 270, 1), 1080, (1920, 1080)),
            ((960, 540, 1), 2160, (3840, 2160)),
            ((480, 270, 1), 2160, (3840, 2160)),
            ((640, 480, 1), 1080, (1440, 1080)),
            ((720, 480, Fraction(8, 9)), 1080, (1440, 1080)),    # 4:3 DV
            ((720, 480, Fraction(32, 27)), 1080, (1920, 1080)),  # 16:9 DV
            ((64, 48, 1), 1001, (1334, 1001)),                   # 1334.67: even, half up
            ((50, 48, 1), 49, (52, 49)),                         # 51.04
            ((1, 1000, 1), 10, (2, 10)),                         # at least 2
        ]
        for (width, height, aspect), out_height, expected in cases:
            with self.subTest(size=(width, height, aspect), height=out_height):
                info = InputInfo(10, height, width, Fraction(30), Fraction(aspect))
                self.assertEqual(size_for_height(info, out_height), expected)

    def test_pixel_aspect_of_a_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            square, wide = Path(tmp) / "square.mkv", Path(tmp) / "wide.mkv"
            _make_video(square, None)
            _make_video(wide, Fraction(4, 3))
            self.assertEqual(probe_input(square).pixel_aspect, 1)
            info = probe_input(wide)
            self.assertEqual((info.width, info.height, info.pixel_aspect),
                             (64, 48, Fraction(4, 3)))
            self.assertEqual(size_for_height(info, 96), (170, 96))  # 170.67


class ArgumentTest(unittest.TestCase):
    def setUp(self):
        self.inference = _inference()
        self.base = ["--input", "in.mp4", "--output", "out.mp4", "--checkpoint", "ck"]

    def parse(self, *extra):
        return self.inference.parse_args([*self.base, *extra])

    def assert_error(self, *extra):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as caught:
            self.parse(*extra)
        self.assertEqual(caught.exception.code, 2)
        return stderr.getvalue().strip().splitlines()[-1]

    def test_height(self):
        self.assertEqual(self.parse("--height", "2160").height, 2160)
        self.assertEqual(self.parse("--height", "1080", "--upscale", "2").height, 1080)
        self.assertIsNone(self.parse().height)

    def test_errors(self):
        self.assertIn("--height must be >= 1", self.assert_error("--height", "0"))
        self.assertIn("not allowed with argument",
                      self.assert_error("--height", "1080", "--resolution", "1920x1080"))
        self.assertIn("invalid int value", self.assert_error("--height", "1080p"))


def _make_video(path, aspect, frames=3, width=64, height=48):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=24)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = width, height, "yuv420p"
        if aspect is not None:
            codec.sample_aspect_ratio = aspect
        for i in range(frames):
            frame = av.VideoFrame.from_ndarray(
                np.full((height, width, 3), 10 * i, np.uint8), format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))


if __name__ == "__main__":
    unittest.main()
