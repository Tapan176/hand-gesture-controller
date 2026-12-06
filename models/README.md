# Model files (never tracked by git)

Everything in this folder except this README is ignored by `.gitignore`.

| File | Size | Needed for |
|---|---|---|
| `hand_landmarker.task` | 7.8 MB | **Required.** MediaPipe hand tracking. |
| `jesture_best.pth` | 125 MB | Optional. Jester R(2+1)D-18 weights (27 classes). Not used by the app; see the README for why. |
| `jesture_checkpoint.pth` | 376 MB | Only to resume training (also holds optimizer state). |

Download the required model:

```
python scripts/download_weights.py
```

Optional Jester weights, from a direct-download URL you host (a GitHub Release asset or a
Hugging Face `/resolve/` link; a Google Drive "view" link will not work):

```
python scripts/download_weights.py --jester --url https://... [--sha256 <hex>]
```

The URL and checksum can also be provided as `GESTURECTL_JESTER_URL` and
`GESTURECTL_JESTER_SHA256`.
