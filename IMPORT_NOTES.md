# Import notes (Drive: Backup/gesture)
Hand-gesture video classification on the 20BN-Jester dataset (PyTorch, 27 classes, 32 frames, 112px).
Raw import, not cleaned.
- train.py            local/GPU training script
- kaggle_train.py     Kaggle-notebook variant of train.py (ZIP dataset path, plots, confusion matrix)
- colab_tpu_gesture.py Colab TPU export (contains !pip / drive.mount / kagglehub.login lines)
- notebooks/          TPU_fixed_gesture_notebook.ipynb (the other two Copy_of_gesture notebooks were left behind as variants)
- requirements.freeze.txt  looks like a full environment dump (boto3, tokenizers, ...). Prune to the real imports.

Left behind on purpose:
- jesture_checkpoint.pth (376 MB), jesture_best.pth (125 MB): over GitHub's 100 MB limit -> host on Hugging Face / Release.
- results/*.csv, Train/Test/Validation.csv (0.2-4.8 MB label lists derived from Jester): regenerate from the dataset.
- app.py, OpenCV-Face-Filters-master (+zip): that is a face-filter demo (dog/cowboy hat/moustache) from a third-party repo, NOT hand gestures.
- The Jester dataset itself (license: research use; do not redistribute).

Gaps for production level: there is no inference/demo script for hand gestures (webcam or video file -> label); add one, plus README, tests, config, .gitignore, requirements pruned to what is imported.
