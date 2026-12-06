# gesturectl

Control your computer, and later an Android phone, with hand gestures from an ordinary
webcam. CPU only, no cloud, no model training required.

![demo](docs/demo.gif)

*Synthetic hands from `tests/fixtures/` replayed through the real pipeline in dry-run. This is
not a camera recording; replace `docs/demo.gif` with a screen capture of `gesturectl run` once
you have one. Regenerate the placeholder with `python scripts/make_demo_gif.py` (needs Pillow).*

- **Pointer, click, right-click, drag and drop** with the index finger and pinches
- **Alt+Tab, browser tab switch, scroll, volume, zoom, show desktop** with hand poses and motion
- **Everything is configurable** in a YAML file; no gesture or key is hardcoded
- **Safety first:** dry-run by default, global kill switch, explicit engage/disengage gesture,
  nothing is sent when the hand is lost or the tracker is unsure
- **Fast:** about 16 ms per frame and 30 FPS on a laptop CPU (Ryzen 5 4600H); the gesture
  logic itself costs about 0.04 ms

> **Platform support.** Windows is the tested target for PC control. Android is supported
> through ADB (see below). **iOS is out of scope:** iOS has no public API for injecting
> touches or key presses from outside an app, so this cannot be done without jailbreaking.

## Setup

Python 3.10, 3.11 or 3.12 (MediaPipe wheels are not available for newer versions yet).

```bash
python -m venv .venv && .venv\Scripts\activate     # or: uv venv --python 3.12
pip install -e ".[tracking,windows]"               # add ",dev" for tests and linting
python scripts/download_weights.py                 # fetches the 7.8 MB hand model
```

## Run

```bash
gesturectl check-config                  # validate the config and list bindings
gesturectl run                           # DRY-RUN: shows the preview and logs actions only
gesturectl run --live                    # sends real mouse and keyboard input
gesturectl run --live --config my.yaml   # your settings merged over the defaults
```

1. Sit in good light, about an arm's length from the camera.
2. **Hold an open palm for 1 s** to engage. The banner turns green.
3. Gesture. **Hold a fist for 1 s** to disengage.
4. `q` or Esc in the preview window quits. `Ctrl+Alt+Q` is the global kill switch.

Always try dry-run first and watch the log to see what each gesture would do.

## Gestures

Coordinates are in your view: "swipe right" means your hand moves to your right.

| Gesture | Action (default) |
|---|---|
| Open palm, hold 1 s | **Engage** |
| Fist, hold 1 s | **Disengage** |
| Index finger up, move | Move the pointer (One-Euro smoothed) |
| Pinch thumb + index, quick | Left click |
| Pinch thumb + middle, quick | Right click |
| Pinch thumb + index, hold, move, release | Drag and drop (mouse down, move, mouse up) |
| Three fingers up, swipe left/right | Alt+Tab / Alt+Shift+Tab; Alt stays held until you drop the pose |
| Two fingers up, swipe left/right | Next / previous browser tab (Ctrl+Tab, Ctrl+Shift+Tab) |
| Two fingers up, move hand up/down | Scroll |
| Thumb + pinky out ("shaka"), move hand up/down | Volume up / down |
| Index + pinky out ("horns"), move hand up/down | Zoom in / out (Ctrl + wheel) |
| Open palm, flick down | Show desktop (Win+D) |

The pointer maps a box inside the camera frame (`pointer.box`) onto the whole screen, so you
never need to reach the frame's edge. Clicks land where the pointer was just *before* the
pinch started, because a fingertip moves while it pinches.

Zoom uses "horns" rather than a thumb-index spread on purpose: closing a spread would
inevitably pass through a pinch and click.

## Safety

| Mechanism | Behaviour |
|---|---|
| Dry-run default | `run` only logs; real input needs `--live` |
| Engage / disengage | Starts disengaged; open palm 1 s to engage, fist 1 s to disengage |
| Kill switch | `Ctrl+Alt+Q` (configurable) releases everything and ignores all input; press again to re-arm, then engage again |
| pyautogui fail-safe | Slam the physical mouse into a screen corner to abort. The app's own pointer never goes within 2 px of an edge, so pointing at a corner cannot trip it |
| Hand lost / low confidence | Hands below `min_confidence`, or of the wrong hand, are ignored. If the hand is gone longer than `hand_lost_grace_s` everything is released |
| Drag safety | A lost hand mid-drag sends Esc (cancels the OS drag) and then releases the button |
| No stuck keys | Held keys and buttons are released on kill, hand loss, disengage, errors and exit, even if the fail-safe fired |

Known limits: Windows will not accept synthetic input into **elevated (administrator)
windows** or the lock screen; only the **primary monitor** is addressed; and on a very dim
scene the tracker gets unreliable (see Troubleshooting).

## Configuration

`src/gesturectl/profiles/windows.yaml` is the fully commented default. Your file is merged
over it: change any value, and set a binding to `null` to remove it. Unknown keys, unknown
events, unknown key names and bad numbers are **errors at load time**, never surprises
during a gesture. Replacing a binding replaces it wholesale.

```yaml
# my.yaml
pinch: {drag_hold_s: 0.5}
safety: {hand: Left, kill_switch: ctrl+shift+f12}
bindings:
  click_right: null                                  # unbind
  open_swipe_down: {action: hotkey, keys: [win, d]}  # rebind
  peace_swipe_right: {action: hotkey, keys: [ctrl, pagedown]}
```

Do not use bare `on:` / `off:` as YAML keys: YAML reads them as booleans.

Actions: `pointer`, `click`, `button_down`, `button_up`, `drag_cancel`, `scroll`, `hotkey`,
`hold_hotkey`, `release_holds`, `axis_key`, `scroll_modifier`, `tap`, `swipe`, `nav`,
`axis_nav`, `axis_swipe`, `noop`. Events are `pointer_move`, `click_left`, `click_right`,
`drag_start`, `drag_end`, `drag_cancel`, `scroll`, `volume`, `zoom`, `enter_<pose>`,
`exit_<pose>`, `<pose>_swipe_<left|right|up|down>`, where pose is one of `point`, `peace`,
`three`, `horns`, `shaka`, `open`, `fist`. `gesturectl check-config` prints the active set.

## Android (phase 2, via ADB)

```bash
# 1. Install Android platform-tools, enable Developer options > USB debugging, plug in, authorise.
adb devices                                           # must say "device"
gesturectl run --backend android                      # dry-run first
gesturectl run --backend android --live [--serial R5CT...]
```

The Android profile (`profiles/android.yaml`) uses **discrete actions only**: a quick
pinch taps where the on-screen pointer was, plus back, home, recents, screen swipes,
scroll and volume. `adb shell input` costs roughly 50 to 150 ms per call, far too slow for a
live pointer. Commands run on a worker thread so they never stall tracking.

USB debugging gives the computer full control of the phone. Only enable it on devices you
own and only authorise computers you trust.

**Not tested here:** the Android backend is unit-tested against a fake `adb`, but has not
been run against a real device. An optional companion app (an AccessibilityService, which
would allow a live pointer and gestures without a cable) is planned, not built.

## Architecture

```
camera (thread, newest frame only) -> HandTracker (MediaPipe Tasks, CPU)
   -> SafetyController (confidence, handedness, engage/disengage, kill switch)
   -> Recognizer (poses, pinch state machine, swipes, axes; One-Euro smoothing)
   -> GestureEvent  --(YAML bindings)-->  Executor  -->  InputBackend
                                                         Windows (pyautogui) | ADB | DryRun
```

`src/gesturectl/`: `capture`, `tracking`, `gestures/` (poses, motion, recognizer), `safety`,
`actions` (mapping and executor), `backends/`, `config` + `profiles/`, `overlay`, `app`,
`cli`. Backends contain no gesture logic; the recognizer contains no OS code.

## The Jester model (optional, not used)

The repository started as a training experiment on 20BN-Jester (R(2+1)D-18, 32 frames at
112 px). It is **not wired in**, because it measured too slow and does not match the task:

| Clip | Threads | Median latency (Ryzen 5 4600H, CPU) |
|---|---|---|
| 32 frames | 6 | **621 ms** |
| 32 frames | 1 | 2935 ms |
| 16 frames | 6 | 342 ms |

That is about 12 times the 50 ms budget, would starve the tracker of CPU, and needs a full
~1 s window before it can answer. Its 27 classes also have no pinch, point or drag. Every
gesture above is a landmark rule instead. Reproduce the numbers:
`gesturectl benchmark-jester` (needs the `jester` extra). The original training scripts are
kept under `training/`.

If the rules ever prove too weak for a gesture, a small classifier over 20 to 30 frames of
normalised landmarks (milliseconds on CPU, trainable on Kaggle or Colab from your own
`gesturectl record` sequences) is the intended upgrade path, not Jester.

**Dataset licence.** 20BN-Jester is licensed for research use. Do not redistribute it. This
repository contains no Jester data, labels or weights, and `.gitignore` keeps it that way.

## Development

```bash
pip install -e ".[dev,tracking,windows]"
ruff check . && ruff format --check . && mypy && pytest
```

Tests need no camera and no display. They replay landmark sequences: small JSON files in
`tests/fixtures/` generated by `python tests/make_fixtures.py` (synthetic hands with
tracker-like jitter). Record real ones with:

```bash
gesturectl record tests/fixtures/my_swipe.json --seconds 5
gesturectl replay tests/fixtures/my_swipe.json        # full pipeline in dry-run, no camera
```

Recorded landmarks are 21 points per frame, not images. Only JSON fixtures are allowed in
git; weights, datasets, CSVs, videos and secrets are ignored.

## Troubleshooting

- **Low FPS / jumpy tracking:** the scene is too dark. Webcams drop their frame rate in dim
  light (one test webcam fell from 30 to 7.5 FPS on DirectShow). Add light. Try
  `--camera-api dshow|msmf|any`. The preview shows FPS and per-stage milliseconds.
- **Pointer is offset on a scaled display:** the app enables DPI awareness; if you still see
  an offset, check for a second monitor (only the primary one is addressed).
- **Nothing happens in some apps:** they are probably running as administrator.
- **Gestures misfire or never fire:** tune `pose.extend_ratio`, `pinch.close_below` and the
  `swipe.*` values. The defaults were tuned on synthetic hands, so expect to adjust them for
  your hand and camera.
- **Hand in the wrong position:** adjust `pointer.box` so your comfortable range fills it.

## Licence

MIT, see `LICENSE`.
