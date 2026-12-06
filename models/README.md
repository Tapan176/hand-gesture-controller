# Model weights (not tracked by git)

Put these files here by hand. They are in your Google Drive at `Backup/gesture/`.

| File | Size | Needed for |
|---|---|---|
| `jesture_best.pth` | 125 MB | Inference and the control app (state_dict of R(2+1)D-18, 27 classes) |
| `jesture_checkpoint.pth` | 376 MB | Only to resume training (also holds optimizer state) |

Drive links:

Publish them for others via a GitHub Release or Hugging Face, and download them from a script in the repo.
