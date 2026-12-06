# Prompt for Claude Code

You are working in `D:\github\hand-gesture-recognition` (Windows, Python). Read IMPORT_NOTES.md and models/README.md first.

## Goal
Turn this repo from a Jester training experiment into a production-quality app that lets a user control their computer (phase 1) and Android phone (phase 2) with hand gestures, using only a webcam.

Gestures and actions to support (all configurable in a YAML file, not hardcoded):
- Move pointer: index finger tip, with smoothing
- Click / right-click: pinch (thumb+index) / pinch (thumb+middle)
- Pick a file and drag-and-drop: pinch-and-hold = mouse down, move, release = mouse up
- Switch app: swipe left/right while in "app-switch" pose (Alt+Tab, with hold)
- Switch browser tab: swipe with two fingers (Ctrl+Tab / Ctrl+Shift+Tab)
- Scroll, volume up/down, show desktop, zoom in/out
- Phase 2 (Android): tap, swipe, back, home, recents via an `InputBackend` for ADB first (`adb shell input`), and an optional companion Android app (AccessibilityService) later. iOS is out of scope; say so in the README.

## Hard requirements
1. Safety first: global kill-switch hotkey, an explicit "engage/disengage" gesture, dry-run mode that only logs actions, pyautogui fail-safe on, and no input when the hand is lost or confidence is low.
2. Architecture: `src/` package with separate modules for capture, hand tracking (MediaPipe Hands/Tasks), gesture recognition (landmark rules + state machine, debouncing, One-Euro smoothing), action mapping (YAML), and `InputBackend` implementations (Windows via pynput/pyautogui, Android via ADB). No gesture logic inside backends.
3. Performance: CPU-only, 30 FPS target, under 50 ms per frame; show an FPS/latency overlay.
4. The existing Jester model (R(2+1)D-18, 32-frame clips, weights in `models/jesture_best.pth`) is OPTIONAL for dynamic gestures. Before wiring it in, benchmark its latency on this CPU and report the numbers. If it is too slow, propose a lighter approach (for example a short landmark-sequence classifier) and ask me before choosing.
5. No weights, datasets, CSVs, videos or secrets in git. Keep `.gitignore` correct. Add a script that downloads weights from a URL I will provide later.
6. Replace `requirements.freeze.txt` with a pruned `pyproject.toml` that lists only what the code imports.
7. Quality: type hints, ruff + pytest, unit tests driven by recorded landmark sequences (no camera needed in CI), a GitHub Actions workflow for lint and tests, a README with a demo GIF placeholder, setup steps and a gestures table.
8. Dataset note: 20BN-Jester is research-use; do not redistribute it, and mention this in the README.

## Process
- Start in plan mode: inspect the repo, then give me a phased plan and any open questions. Wait for my approval.
- Work in small commits with clear messages. Run tests and lint before each commit. Do not push and do not create remote repos.
- After each phase, tell me what works, what you verified by running it, and what you could not test (for example Android without a device).
