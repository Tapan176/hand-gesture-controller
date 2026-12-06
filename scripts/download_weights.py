"""Download model files into models/ (never committed to git).

    python scripts/download_weights.py                  # MediaPipe hand_landmarker.task
    python scripts/download_weights.py --jester --url URL [--sha256 HEX]

The Jester weights are optional; the app does not need them. Give a *direct* download URL
(a GitHub Release asset or a Hugging Face ``/resolve/`` link). A Google Drive "view" link
returns an HTML page, not the file, and is rejected by the size and format checks.
The URL and checksum may also come from GESTURECTL_JESTER_URL / GESTURECTL_JESTER_SHA256.

Standard library only, so it runs before the project is installed.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/"
    "float16/1/hand_landmarker.task"
)
# Pinned on first download (trust on first use) so later downloads are verified.
HAND_LANDMARKER_SHA256: str | None = (
    "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
)
MAX_BYTES = 1 << 30  # 1 GiB: far above the 125 MB Jester weights, still bounded
CHUNK = 1 << 20


class DownloadError(Exception):
    pass


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def validate_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise DownloadError("only https:// URLs are accepted")


def download(url: str, dest: Path, sha256: str | None = None, max_bytes: int = MAX_BYTES) -> Path:
    """Download atomically (``.part`` then rename). Verifies the checksum when given."""
    validate_url(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and sha256 and sha256_of(dest) == sha256.lower():
        print(f"{dest.name}: already present and verified")
        return dest
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "gesturectl-download"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp, part.open("wb") as out:
            ctype = resp.headers.get("Content-Type", "")
            if ctype.startswith("text/html"):
                raise DownloadError(
                    "the URL returned a web page, not a file (is it a direct-download link?)"
                )
            total = 0
            while chunk := resp.read(CHUNK):
                total += len(chunk)
                if total > max_bytes:
                    raise DownloadError(f"download exceeds the {max_bytes} byte limit")
                out.write(chunk)
        if sha256 and sha256_of(part) != sha256.lower():
            raise DownloadError("sha256 mismatch: refusing to keep the file")
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)
    print(f"{dest.name}: {dest.stat().st_size / 1e6:.1f} MB, sha256 {sha256_of(dest)}")
    return dest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--jester", action="store_true", help="download the optional Jester weights")
    p.add_argument("--url", help="direct https URL (Jester)")
    p.add_argument("--sha256", help="expected sha256 (Jester)")
    p.add_argument("--out", type=Path, help="override the output file name inside models/")
    args = p.parse_args(argv)

    try:
        if args.jester:
            url = args.url or os.environ.get("GESTURECTL_JESTER_URL")
            if not url:
                p.error("--jester needs --url (or GESTURECTL_JESTER_URL)")
            sha = args.sha256 or os.environ.get("GESTURECTL_JESTER_SHA256")
            name = args.out.name if args.out else "jesture_best.pth"
            download(url, MODELS_DIR / name, sha)
        else:
            name = args.out.name if args.out else "hand_landmarker.task"
            download(args.url or HAND_LANDMARKER_URL, MODELS_DIR / name, HAND_LANDMARKER_SHA256)
    except DownloadError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
