# Stroke Highlights

Review tennis shots and create separate forehand/backhand MP4 compilations.
Video processing stays on your device; videos, frames, poses, and shot lists are
not uploaded.

In `npm run dev`, **Test clips** beside Video opens a picker for the local
recordings (`small-clip.mov`, `inputs/long-demo-last-5-minutes.mp4`, and
`outputs/adaspot-comparison-input.mp4`) and the clips in
`outputs/regression-review-v1/clips/`. Loading one replaces the current video and
shot list. Missing files are omitted. The picker and clip endpoint are dev-only;
recordings are never copied into the production build.

Shots are found by [tennis-shot-classifier](https://github.com/lawang24/tennis-shot-classifier)
v0.1.0, the same released model in both entry points:

| | Package | Install |
| --- | --- | --- |
| Browser app | [`tennis-shot-classifier`](https://www.npmjs.com/package/tennis-shot-classifier) on npm | `npm ci`, then `npm run setup` downloads the models |
| Python CLI | `tennis-shot-classifier` from its Git tag | `uv sync`, models included |

Both are much slower than real time.

The model choice, retired approaches, exact experiment settings, and measured
results are recorded in [experiments/DECISIONS.md](experiments/DECISIONS.md).

## Setup

The browser app needs Node.js 22+ and npm. The Python CLI needs
[uv](https://docs.astral.sh/uv/) and Git; uv installs a suitable Python (3.10–3.12)
if you don't have one. CLI video export needs FFmpeg (`brew install ffmpeg` on macOS).

### Python CLI

```bash
uv sync
uv run tennis-shot-classifier setup
```

`uv sync` installs the shot classifier from its tagged release, the install its
[README](https://github.com/lawang24/tennis-shot-classifier#use-it-in-your-project)
describes, and `uv.lock` pins the exact commit. Its models are included (about
130 MB), so there is nothing else to download. The second command is an optional
check that prints `Verified Stroke GRU…`. Then [find your shots](#python-cli-1).

To move to a newer release, change the tag in `pyproject.toml` and run `uv sync`.

### Browser app

```bash
npm ci
npm run dev
```

Open the Vite URL, normally **http://127.0.0.1:5173**. `package.json` pins the
classifier to exactly 0.1.0. Before the first start, `npm run setup` runs the
package's `tennis-shot-classifier install-runtime` into `public/runtime/`: it copies
the worker, OpenCV.js and ONNX Runtime Web, and downloads the five models (about
125 MB), checking each against the release's SHA-256. Later runs skip models that
are already verified. Generated runtime files are ignored by Git. The running
website is static and needs no Python, server, credentials, or API key.

To move to a newer release, change the version in `package.json` and run
`npm install` and `npm run setup`. Model accuracy is checked in the
[classifier's repository](https://github.com/lawang24/tennis-shot-classifier), not here;
move the Python and npm pins together so both entry points stay on one release.

## Browser workflow

1. Choose a recording. The full video becomes available immediately.
2. Set the playing hand, clip padding, and mirrored-video option. The classifier
   follows only the **near-court player**. It starts loading its models as soon as
   a video is chosen.
3. Click **Detect shots**. The classifier tracks the player, ball and racket at
   30 per second in Web Workers, on WebGPU when available, and scores two-second
   windows. Included forehands and backhands are compiled automatically. This is
   slower than real time: 4–6 second clips took 17–50 seconds each on a 2019 Intel
   MacBook Pro.
4. Review each excerpt. Adjust its start/end or category, exclude a false
   detection, or add a missed shot at the playhead. Editing invalidates old reels.
5. Compile again and download each MP4. Overlapping excerpts are merged, source
   audio is retained when present, and browser export uses 30 FPS.
6. **Save shot list** downloads JSON. To resume, reopen the original recording and
   use **Load shot list**. Reloading the main app otherwise clears its session.

Manual shot review and compilation also work without detection. Cancel stops the
active worker and retains the video and existing shot list.

The package decodes with WebCodecs when it can and otherwise retries with the
browser's `<video>` element, with fresh tracking state. Cancellation stops the
analysis without restarting it. The threshold (0.95) and minimum gap (1.5 s) are the
model's defaults.

The browser and the CLI run the same models (identical SHA-256), but decode video
differently, so their results can differ slightly. A shot list from the CLI's
`stroke-review.json` also opens here with **Load shot list**.

Use a fixed camera behind the baseline with the near player fully visible.
The model distinguishes forehand, backhand, serve, and no shot. No shot produces
no event. Serves are excluded `unknown` events with `serve` retained in the note;
only forehands/backhands enter compilations. This remains experimental recognition,
not a substitute for reviewing the video.

### Browser limits and hosting

- Static app with local `blob:` video URLs, no upload endpoint, database,
  or remote inference. All model/WASM requests go to the same website.
- The published GitHub Pages site uses Google Analytics for basic visit metrics,
  sharing the Personal Website stream (`G-6HQ3HT02XW`). Filter reports by page path
  `/stroke-highlights/`. Analytics is disabled in development and on other hosts.
  No custom events send video contents, filenames, poses, or shot lists. Keep
  enhanced measurement disabled in the shared stream. Advertising signals are
  disabled, and page URLs omit query strings and fragments.
- Requires a current desktop browser with WebAssembly, Web Workers, OffscreenCanvas,
  and support for the input codec. H.264 MP4 is recommended. MOV does not guarantee
  HEVC support. Inputs are limited to 500 MB; shorter clips work best.
- The first detection downloads about 165 MB from the site: the models, OpenCV.js
  and ONNX Runtime Web.
- The classifier and FFmpeg run in workers. FFmpeg uses WORKERFS to avoid duplicating the
  source file in its WASM filesystem. Long recordings can still exceed memory.
- The app is not an offline PWA: loading/reloading needs its static assets.

```bash
npm run build
npm run preview
```

Build output is `dist/`; never host the repository root or personal recordings.
GitHub Pages is deployed by [the Pages workflow](.github/workflows/pages.yml).
Every push to `main` installs locked npm dependencies, downloads the classifier runtime,
runs the JavaScript tests, builds the app, and deploys only `dist/` after success.
Pull requests targeting `main` run the same tests and build without deploying.
You can also rerun a deployment using **Actions → Test, build, and deploy Pages →
Run workflow** on `main`. Pages settings must use **GitHub Actions** as the source;
the old `gh-pages` branch is retained as a historical build and is no longer used.

Relative asset paths support subdirectory hosting when the URL ends with `/`.
Serve `.wasm` as `application/wasm`. No cross-origin isolation is required; without
it, ONNX Runtime Web runs single-threaded on WebAssembly. The document has a
restrictive CSP. The classifier's workers load OpenCV.js and ONNX Runtime Web; if
your host applies CSP to worker responses, allow `'wasm-unsafe-eval'` there too.

### Model attribution

Shot recognition uses [tennis-shot-classifier](https://github.com/lawang24/tennis-shot-classifier)
0.1.0. Its own code and stroke classifier are MIT. The ball tracker is GridTrackNet
(MIT). The pose and racket models are Ultralytics YOLO26 under AGPL-3.0, which can
require you to offer your source code under the AGPL if you distribute software
built on them or let people use a modified version over a network. The published
website serves these models unmodified, and this repository's source is public.
This repository does not contain the models: `npm run setup` and `uv sync` download
them. [Details](https://github.com/lawang24/tennis-shot-classifier/blob/v0.1.0/THIRD_PARTY_NOTICES.md)

## Python CLI

```bash
uv run python stroke_highlights.py tennis.mp4 --output-dir outputs/session
```

Analysis runs on the CPU and is much slower than real time: about 10 minutes per
minute of video on a 2019 Intel MacBook Pro. Progress and the time left are printed.
Try the first 30 seconds, without exporting video, first:

```bash
uv run python stroke_highlights.py tennis.mp4 \
  --output-dir outputs/trial --analyze-only --limit 30
```

Outputs:

- `strokes.csv`: proposed shot times, label, score, inclusion flag, and reason.
- `stroke-review.json`: loadable in the browser with the same source video.
- `shot-analysis.json`: the classifier's full result, including the player's joints,
  ball and racket in every frame. Read it with `tennis_shot_classifier.Analysis.load`.
- `forehands.mp4` / `backhands.mp4`: included-category compilations, unless using
  `--analyze-only`. Empty categories do not create an MP4.

Serves are listed as excluded `unknown` rows, with `serve` in the reason.

Review the list before sharing a reel: detection can miss shots and report shots
that didn't happen.

| Option | Default | Purpose |
| --- | --- | --- |
| `--handedness` | `right` | The near player's racket hand: `right` or `left` |
| `--mirrored` | off | The recording itself is horizontally flipped |
| `--before`, `--after` | 1.2, 0.9 s | Excerpt padding |
| `--threshold` | model's, 0.95 | Minimum shot probability. Lower finds more shots and more false ones |
| `--min-gap` | model's, 1.5 s | Minimum time between two shots |
| `--stroke` | `both` | Export forehand, backhand, or both |
| `--limit` | off | Analyze only the first seconds |
| `--overwrite` | off | Replace existing results; reuse the saved analysis |

Changing the threshold, minimum gap or padding with `--overwrite` reuses the saved
analysis and takes seconds. Changing the video, handedness, mirroring or limit needs
a new output directory. Original videos are never overwritten.

Edit the CSV's categories, inclusion flags, or excerpt bounds, then export it
without running the model again:

```bash
uv run python stroke_highlights.py tennis.mp4 --output-dir outputs/reviewed \
  --events-csv outputs/session/strokes.csv
```

Use constant-frame-rate input for repeatable timing. For variable-frame-rate or
inconsistently decoded MOV files, normalize to a new source first:

```bash
ffmpeg -i input.mov -map 0:v:0 -map '0:a:0?' -vf fps=30 \
  -c:v libx264 -crf 20 -pix_fmt yuv420p -c:a aac source-30fps.mp4
```

## Tests

[The decision log](experiments/DECISIONS.md) keeps the history of the motion
heuristic, MediaPipe, AdaSpot and Tennis RNN trials, and of the move to
tennis-shot-classifier.

```bash
uv run python -m unittest discover -s tests -p 'test_*.py'
npm run setup
npm test
npm run build
```

Tests cover the installed classifier and its bundled models on a short blank video,
CLI options, output protection, saved-analysis reuse, handedness, serve handling,
the browser's shot mapping, review validation,
and actual FFmpeg audio/silent-input exports. These verify implementation, not
recognition accuracy, which the classifier's repository measures.
