import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from tennis_shot_classifier import Shot

from shot_classifier import detect_shots, flip_input, load_or_analyze, readable_limit, shots_to_events
from stroke_highlights import main, parse_args


def shot(time, stroke, score=.99):
    return Shot(time, max(0, time - 1.2), time + .9, stroke, score)


class ShotClassifierTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def video(self, frames=15):
        path = self.root / "video.avi"  # OpenCV can write MJPEG on every platform.
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 180))
        for _ in range(frames):
            writer.write(np.full((180, 320, 3), 90, np.uint8))
        writer.release()
        return path

    def test_only_groundstrokes_are_included(self):
        events = shots_to_events([shot(.5, "forehand"), shot(3, "serve"), shot(5, "backhand"), shot(7, "volley")],
                                 7.5, before=1, after=2)
        self.assertEqual([e["stroke"] for e in events], ["forehand", "unknown", "backhand", "unknown"])
        self.assertEqual([e["include"] for e in events], [True, False, True, False])
        self.assertIn("serve", events[1]["reason"])
        self.assertEqual((events[0]["start"], events[0]["end"]), (0, 2.5))  # Clamped to the start.
        self.assertEqual((events[3]["start"], events[3]["end"]), (6, 7.5))  # Clamped to the end.

    def test_left_handers_are_flipped_to_look_right_handed(self):
        self.assertFalse(flip_input(False, "right"))
        self.assertTrue(flip_input(True, "right"))
        self.assertTrue(flip_input(False, "left"))
        self.assertFalse(flip_input(True, "left"))

    def test_unreadable_final_frames_are_left_out(self):
        class Capture:
            def __init__(self, fps, reported, readable):
                self.values = {cv2.CAP_PROP_FPS: fps, cv2.CAP_PROP_FRAME_COUNT: reported}
                self.left = readable
            def get(self, key): return self.values[key]
            def grab(self): self.left -= 1; return self.left >= 0
            def release(self): pass

        def limit(fps, reported, readable, requested=None):
            with patch("shot_classifier.cv2.VideoCapture", return_value=Capture(fps, reported, readable)):
                return readable_limit("video.mov", requested)
        self.assertIsNone(limit(30, 300, 300))
        self.assertEqual(limit(30, 300, 290, requested=5), 5)  # The missing frames are not needed.
        for fps in (10, 24, 25, 29.642, 30, 50, 60):
            for readable in range(960, 1000):
                seconds = limit(fps, 1000, readable)
                # The package samples source frames with this rounding; the last must be readable.
                self.assertLess(int((round(seconds * 30) - 1) * fps / 30 + .5), readable)
        with self.assertRaisesRegex(ValueError, "constant frame rate"):
            limit(30, 300, 200)

    def test_installed_models_run_and_the_analysis_is_reused(self):
        """Runs the real package and its bundled models on a blank half-second video."""
        source = self.video()
        args = SimpleNamespace(mirrored=False, handedness="right", limit=None, threshold=None, min_gap=None,
                               before=1.2, after=.9)
        with contextlib.redirect_stdout(io.StringIO()):
            events, settings = detect_shots(source, args, self.root)
            self.assertEqual(events, [])
            self.assertEqual(settings["package"], "tennis-shot-classifier 0.1.0")
            self.assertEqual((settings["threshold"], settings["min_gap"]), (.95, 1.5))
            with patch("shot_classifier.Analyzer", side_effect=AssertionError("models should not run again")):
                args.threshold = .5
                self.assertEqual(detect_shots(source, args, self.root)[1]["threshold"], .5)
                with self.assertRaisesRegex(ValueError, "different input or setting"):
                    load_or_analyze(source, self.root, handedness="left")

    def test_default_cli_and_output_protection(self):
        source, output = self.video(), self.root / "results"
        event = dict(id=1, time=.2, start=0, end=.4, stroke="forehand", score=.99, include=True, reason="test")
        argv = [str(source), "--output-dir", str(output), "--analyze-only"]
        with patch("shot_classifier.detect_shots", return_value=([event], {"threshold": .95})) as detect, \
                contextlib.redirect_stdout(io.StringIO()):
            main(argv)
            review = json.loads((output / "stroke-review.json").read_text())
            self.assertEqual(review["classifier"], "tennis-shot-classifier")
            self.assertEqual(review["settings"]["threshold"], .95)
            self.assertEqual(review["events"], [event])
            with self.assertRaisesRegex(SystemExit, "Cannot replace"):
                main(argv)
            self.assertEqual(detect.call_count, 1)

    def test_cli_rejects_unsupported_settings(self):
        base = ["video.mp4", "--output-dir", "test"]
        parse_args(base + ["--threshold", "0.8", "--min-gap", "1"])
        for extra in (["--player", "far"], ["--threshold", "1.1"], ["--threshold", "0"], ["--min-gap", "0"],
                      ["--classifier", "tennis-rnn"], ["--min-player-height", "0.2"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(base + extra)


if __name__ == "__main__":
    unittest.main()
