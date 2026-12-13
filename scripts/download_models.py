"""Download the trained model weights from the GitHub release into models/.

Usage:  python scripts/download_models.py [--models tfidf_lr bilstm distilbert] [--tag v1.0]

Works for a public repo (plain HTTPS) and for a private repo when the GitHub CLI `gh` is installed and
logged in with access. Every archive is checked against its SHA-256 before it is extracted.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

REPO = "mubakli/phishing-email-detection"
ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
SHA256 = {
    "tfidf_lr.zip": "b3e796286a31ee0f92d76ad9c041f39896d6ab50b1b12571242dceff43386e06",
    "bilstm.zip": "ba173a4b969aa0affa7aa0092d7747b2e73c94f06d21c04f173111849a69916b",
    "distilbert.zip": "38cbea3bb9097163de1564a5ba4f166e366ba85f946304b8ef065aea1e2c7d17",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(name: str, tag: str, dest: Path) -> None:
    url = f"https://github.com/{REPO}/releases/download/{tag}/{name}"
    try:
        print(f"downloading {url}")
        with urllib.request.urlopen(url) as response, dest.open("wb") as out:
            shutil.copyfileobj(response, out)
        return
    except Exception as error:  # private repo -> 404; fall back to the authenticated GitHub CLI
        print(f"  plain download failed ({error}); trying `gh release download`")
    if shutil.which("gh") is None:
        raise SystemExit("Repository is private: install the GitHub CLI and run `gh auth login`, or make the repo public.")
    subprocess.run(["gh", "release", "download", tag, "--repo", REPO, "--pattern", name,
                    "--dir", str(dest.parent), "--clobber"], check=True)


def extract(archive: Path) -> None:
    with zipfile.ZipFile(archive) as zf:
        for member in zf.namelist():  # refuse absolute paths / path traversal
            target = (MODELS_DIR / member).resolve()
            if not target.is_relative_to(MODELS_DIR.resolve()):
                raise SystemExit(f"unsafe path in {archive.name}: {member}")
        zf.extractall(MODELS_DIR)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["tfidf_lr", "bilstm", "distilbert"],
                        choices=["tfidf_lr", "bilstm", "distilbert"])
    parser.add_argument("--tag", default="v1.0")
    args = parser.parse_args()
    MODELS_DIR.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for model in args.models:
            name = f"{model}.zip"
            archive = Path(tmp) / name
            fetch(name, args.tag, archive)
            digest = sha256(archive)
            if digest != SHA256[name]:
                raise SystemExit(f"checksum mismatch for {name}: {digest}")
            extract(archive)
            print(f"  ok -> models/{model}/")


if __name__ == "__main__":
    main()
