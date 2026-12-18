# Classifier experiments and decisions

## 2026-11-15 — Select Tennis RNN as the only supported classifier

**Decision:** use Antoine Keller's pretrained MoveNet + GRU Tennis RNN in the
Python CLI and browser. Remove the YOLO/MediaPipe motion heuristics and AdaSpot
inference paths, their selectors, model setup scripts, and dependencies. Retain
historical prediction files and the comparison viewer for inspecting experiments.
The user accepted this choice after trying the review workflow.

This is a practical product decision, **not a measured accuracy win**. We tested
one short recording and did not finish a ground-truth benchmark. Matching a second
model's label does not establish correctness; fewer proposals do not establish
fewer false positives or better recall.

### Recording and evaluation

- Source: `outputs/adaspot-comparison-input.mp4`, normalized from `small-clip.mov`.
- Duration: 35.1667 seconds; 1,055 frames at 30 FPS; 1920×1080; 41,602,524 bytes.
- Fixed, low courtside/baseline camera; near player, right-handed, not mirrored.
- We normalized the MOV because its reported and decoded frame counts differed.
- Comparison tolerance: ±0.5 seconds, one-to-one matching.
- Raw video remains local/ignored. Small prediction/settings snapshots are stored
  in [the experiment folder](2026-11-15-classifier-selection/).

### What we tried

| Candidate / configuration | Result on this recording | Assessment and disposition |
| --- | --- | --- |
| YOLO pose + wrist-motion rules | 7 proposals: 2 forehand, 3 backhand, 2 unknown | Useful initial baseline; relies on wrist position, swing direction, and camera/handedness assumptions. Removed from active inference. |
| MediaPipe + browser motion rules | Implemented and checked using synthetic motion tests and browser smoke tests; not separately benchmarked on this recording | Different pose estimator from Python. No measured accuracy parity. Removed rather than retaining a hidden alternative browser classifier. |
| AdaSpot F3Set-small, threshold 0.30, min gap 0.5 s | 0 proposals | Default event × court-side scores were too low for useful output on this clip. |
| AdaSpot F3Set-small, exploratory threshold 0.05, min gap 0.5 s | 3 proposals: 2 forehand, 1 backhand | Limited overlap with baseline; camera/domain mismatch is a hypothesis, not proven. Removed from active inference. |
| Tennis RNN, threshold 0.98, min gap 2.0 s | 5 proposals: 3 forehand, 2 backhand | All five match the heuristic's five labeled moments; four labels agree, one differs. Selected for further use and evaluation. |

Tennis RNN proposals: **7.017 s backhand, 10.650 s forehand, 23.650 s
forehand, 27.817 s backhand, 31.017 s forehand**. At approximately 10.6 s,
Tennis RNN and AdaSpot predict forehand; the heuristic predicts backhand. This is
the key label disagreement to validate manually. The heuristic's two extra unknown
events and AdaSpot's unmatched proposals are not automatically false detections.

### Model provenance and implementation details

- [Tennis shot recognition](https://github.com/antoinekeller/tennis_shot_recognition):
  commit `6fdfd938f8d6893e2c926eb12fcc7f9bfc3e792f`, `tennis_rnn.h5` SHA-256
  `17dcbc5aba7ac4b88378bc0f8e02ed548de7c749f58c6ccb4969daa39020ade6`.
  MoveNet Lightning float16 v4 SHA-256
  `0fac2226112d0371903ca86e3853cec24ef603a0b2f96f589b180f0ebdd135ab`.
  GRU(24) → Dense(8, ReLU) → Dense(4, softmax); class order backhand,
  forehand, neutral, serve. The upstream notebook reuses training folders in its
  test data, so its reported accuracy is not independent evidence.
- Tennis RNN preprocessing retains the upstream BGR convention, letterboxing to
  192×192, crop-local `(y,x)` features for 13 joints, 1.3× square crop tracking,
  and x reflection for left-handers. Our adapter samples 30 Hz, requires complete
  valid 30-frame sequences, timestamps them at their centers, and consolidates
  confident runs with cross-class suppression. Neutral creates no proposal;
  serves become excluded `unknown` events with the reason preserved.
- [AdaSpot](https://github.com/arturxe2/AdaSpot): source commit
  `6a46bbc0f4b3120d75ebcd6179c7275449388431`; [F3Set_small-1 checkpoint](https://huggingface.co/arturxe/AdaSpot/tree/main/F3Set_small-1)
  revision `5bdac671e2a6eae860d4d097758c977149559449`, SHA-256
  `d502016ff6f12290a1e3cace9108e08866603aa19bfca0c4abed56419f5068be`.
  Adapter used 100-frame RGB windows, 50-frame overlap, 796×448 frames, and
  foreground × court-side peaks plus the hand head. This differed from upstream's
  1,108-class benchmark postprocessing. CPU inference worked; full-window MPS
  inference caused heavy memory pressure on this 8 GB Mac.
- F3ED and E2E-Spot were researched as alternatives, but were not integrated or
  run here. Published benchmark results were not treated as local measurements.

### What would change this decision

Label complete recordings (including missed shots), split evaluation by recording,
and measure per-class precision/recall, label accuracy at matched contacts, timing
error, and runtime. Include different players, handedness, and camera angles.
Revisit the default if another model wins on those held-out clips. Browser/Python
pixel decoding can differ even with the same model weights; check both runtimes.

### Default-only integration verification

After removing the alternatives, the default CLI rerun reproduced all five
original Tennis RNN events exactly. The browser worker analyzed the full same
recording and returned the same five labels, with a maximum timestamp difference
of 0.067 seconds. See [the browser verification result](2026-11-15-classifier-selection/tennis-rnn-browser-verification.json).
The browser's numeric GRU passed comparison with Keras reference probabilities;
14 Python tests, 6 browser-logic tests, and the production build passed. The full
browser inference check used a local fixture page invoking the app's video-analysis
function; the embedded browser file chooser could not be automated in this check.
The app's file-selection logic was unchanged.

## 2026-12-14 — Move the Python CLI to tennis-shot-classifier v0.1.0

**Change:** at the user's request, the CLI and the regression suggester use the
released [tennis-shot-classifier](https://github.com/lawang24/tennis-shot-classifier)
package, installed the way its README describes. The browser app still uses Tennis
RNN: the package offers only a Python API and command line.

The user saw the results below and chose to keep the change on 2026-12-14.

**The regression gate fails.** On the 20 frozen clips, with default settings:

| | Tennis RNN, browser (recorded 2026-11-15) | tennis-shot-classifier v0.1.0 |
| --- | ---: | ---: |
| Forehands missed, of 5 | 0 | **2** (clip-013, clip-019) |
| Backhands missed, of 2 | 0 | 0 |
| Negative clips with a false call, of 13 | 0 | **6** (clips 002, 003, 006, 007, 009, 021) |
| Clips without tracking | 6 | 3 |

Both missed forehands score highest as backhands, below the 0.95 threshold, so a
lower threshold would add wrong labels rather than recover them. The corpus is small
and comes from two recordings. On its own larger benchmark, the package reports 95.5%
against 34.3% for Tennis RNN. Neither result settles which is better on new footage.
[Full results](2026-12-14-tennis-shot-classifier-v0.1.0.json)

Findings from the integration:

- **Setup:** TensorFlow 2.20 has no Intel macOS build, so `uv sync` failed there. The
  package does not need TensorFlow, and setup now works.
- **Speed:** 10 seconds of video took 1 min 46 s on an Intel i7-9750H, including loading.
- **Left-handers:** the package has no option for them, so the adapter flips the video. On
  a 5-second left-handed clip this found the serve and forehand; unflipped, the
  forehand was missed.
- **Unreadable last frames:** v0.1.0 stops with a `KeyError` at the end of the analysis if
  a file reports more frames than can be decoded. The adapter leaves those frames out.
- **OpenCV 5.1** shifts the colors of HDR iPhone video by about 21 of 255 levels compared
  with earlier versions. Clip results did not change, but the dependency stays below
  5.1 to keep the models' input the same as the release's.

## 2026-12-17 — Move the browser app to the tennis-shot-classifier npm package

**Change:** the package was published to npm as
[`tennis-shot-classifier` 0.1.0](https://www.npmjs.com/package/tennis-shot-classifier),
and the user asked for the website to use it. **Detect shots** now calls its
`analyzeVideo`, installed with `npm install` and set up with its
`install-runtime` command, as its README describes. `package.json` pins exactly
0.1.0. Tennis RNN, MoveNet, TensorFlow.js, the sequential decoder and their setup
scripts are removed; the site build no longer needs Python.

The npm models are byte-identical to the Python package's (same SHA-256 for all
five), so both entry points run the same release.

**The browser gate fails the same way as the CLI.** Fresh browser inference on the
same 20 frozen clips (frozen-r26-5c6a5b5b9ed8, hashes verified), default settings,
right-handed, Chrome 156 on an Intel i7-9750H:

| | Tennis RNN, browser (recorded 2026-11-15) | npm package, browser | Python package (2026-12-14) |
| --- | ---: | ---: | ---: |
| Clips correct, of 20 | 20 | 12 | 12 |
| Forehands missed, of 5 | 0 | **2** (clip-013, clip-019) | 2 (same clips) |
| Backhands missed, of 2 | 0 | 0 | 0 |
| Negative clips with a false call, of 13 | 0 | **6** (002, 003, 006, 007, 009, 021) | 6 (same clips) |
| Clips without tracking | 6 | 3 (008, 012, 017) | 3 (same clips) |

Every clip got the same verdict and the same number of scored windows as in the
Python run. Shot times differ on 4 clips, by up to 0.8 s, and clip-009 has one false
backhand instead of two, because the browser decodes video differently. Analysis took
17–50 s per 4–6 s clip, 11 minutes for all 20.
[Full results](2026-12-17-browser-regression-tennis-shot-classifier-v0.1.0.json)

Other checks: a fresh copy with an empty npm cache installs with `npm ci` and builds
with `npm run build`, leaving the lockfile unchanged. The production build works under a
`/stroke-highlights/` subpath with the page's CSP. The site now downloads about 165 MB
on the first detection, against about 5 MB before.

On the 35-second `small-clip.mov`, **Detect shots** took about 3 min 20 s and found the
same five shots as the CLI (three backhands, two forehands), 0.2–1.1 s later.

## 2026-12-18 — Keep the browser switch; drop this repository's accuracy checks

The user saw the browser results above, chose to keep the website on
tennis-shot-classifier, and moved model accuracy checks to the
[tennis-shot-classifier](https://github.com/lawang24/tennis-shot-classifier) repository.
Removed here: the human review tool (`regression_review.py`, `web/dataset-review/`), the
browser regression runner and shared scorer, the evaluation policy and its procedure doc,
and the archived classifier comparison viewer (`review_comparison.py`, `web/comparison/`).
The results in this log and the JSON files beside it stay as history. A new classifier
release is adopted by moving the npm and Python pins together.

## Future entries

For each experiment, append the date, hypothesis, exact source/model revisions,
data split and camera setup, settings, results/artifact links, limitations, and
the decision. Keep old entries as the history rather than rewriting the outcome.
