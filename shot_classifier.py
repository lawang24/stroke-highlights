"""Shot detection with the released tennis-shot-classifier package.

The package is installed by `uv sync` at the release pinned in pyproject.toml, with its models.
This adapter only uses its public API, caches the slow analysis and adds excerpt padding.
"""

from importlib.metadata import version
import json
import time

import cv2
from tennis_shot_classifier import Analysis, Analyzer

PACKAGE = "tennis-shot-classifier"
STROKES = ("forehand", "backhand")


def flip_input(mirrored, handedness):
    """Whether the package should flip the video.

    The model is trained on right-handed players and has no handedness option. A left-hander's
    strokes look right-handed when flipped; a mirrored left-hander already looks right-handed.
    """
    return mirrored != (handedness == "left")


def shots_to_events(shots, duration, before=1.2, after=.9):
    """Only forehands and backhands are compiled. Keep other strokes as excluded `unknown` rows."""
    events = []
    for index, shot in enumerate(shots, 1):
        known = shot.stroke in STROKES
        events.append({"id": index, "time": shot.time, "start": round(max(0, shot.time - before), 3),
                       "end": round(min(duration, shot.time + after), 3),
                       "stroke": shot.stroke if known else "unknown", "score": shot.score,
                       "include": known, "reason": f"Tennis Shot Classifier: {shot.stroke}"})
    return events


def readable_limit(source, limit=None):
    """Return a limit that keeps the package off frames the file reports but cannot decode.

    Phone recordings often report a few extra frames. Release v0.1.0 fails on them at the very end
    of the analysis, so count the readable frames first. This takes seconds, not minutes.
    """
    capture = cv2.VideoCapture(str(source))
    try:
        fps, reported = capture.get(cv2.CAP_PROP_FPS), int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        wanted = reported if limit is None else min(reported, int(limit * fps) + 1)
        readable = 0
        while readable < wanted and capture.grab():
            readable += 1
    finally:
        capture.release()
    if readable == wanted:
        return limit
    if readable < .95 * wanted or readable < 2:
        raise ValueError(f"Only {readable} of {wanted} video frames could be read. "
                         "Convert the video to a constant frame rate first (see the README).")
    # Stop one frame early: the package rounds sample times up to the next frame.
    return (readable - 1) / fps


def print_progress(step=.05):
    """Report every 5%, with the time left. Analysis is much slower than real time."""
    started, reported = time.monotonic(), 0

    def update(done):
        nonlocal reported
        if done - reported >= step or done >= 1 > reported:
            reported = done
            left = (time.monotonic() - started) * (1 - done) / done
            print(f"Analyzed {done:.0%}" + (f", about {left / 60:.1f} min left" if done < 1 else ""), flush=True)
    return update


def load_or_analyze(source, directory, *, mirrored=False, handedness="right", limit=None,
                    analyzer=None, on_progress=None):
    """Return the package's `Analysis`, reusing the one saved in `directory` for the same input."""
    saved, details = directory / "shot-analysis.json", directory / "shot-analysis.input.json"
    flipped = flip_input(mirrored, handedness)
    identity = {"package": f"{PACKAGE} {version(PACKAGE)}", "source": str(source),
                "size": source.stat().st_size, "mtime_ns": source.stat().st_mtime_ns,
                "flipped": flipped, "limit": limit}
    if saved.exists() and details.exists():
        if json.loads(details.read_text()) != identity:
            raise ValueError(f"Saved analysis is for a different input or setting: {saved}. "
                             "Choose a new output directory.")
        print(f"Reusing saved analysis: {saved}", flush=True)
        return Analysis.load(saved)
    result = (analyzer or Analyzer()).analyze(source, mirrored=flipped, limit=readable_limit(source, limit),
                                             on_progress=on_progress)
    result.save(saved)
    details.write_text(json.dumps(identity, indent=2) + "\n")  # Written last: marks a complete analysis.
    return result


def detect_shots(source, args, directory):
    """Return the shot list and the detection settings that produced it."""
    result = load_or_analyze(source, directory, mirrored=args.mirrored, handedness=args.handedness,
                             limit=args.limit, on_progress=print_progress())
    shots = result.find_shots(threshold=args.threshold, min_gap=args.min_gap)
    tracked = sum(frame.joints is not None for frame in result.frames)
    print(f"Player tracked in {tracked}/{len(result.frames)} frames; {len(result.scores)} scored windows", flush=True)
    settings = {"package": f"{PACKAGE} {version(PACKAGE)}", "model": result.model.name,
                "checkpoint": result.model.checkpoint,
                "threshold": result.model.threshold if args.threshold is None else args.threshold,
                "min_gap": result.model.min_gap if args.min_gap is None else args.min_gap}
    return shots_to_events(shots, result.video.duration, args.before, args.after), settings
