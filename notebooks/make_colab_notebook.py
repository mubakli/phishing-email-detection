"""Generates notebooks/colab_train.ipynb (edit this file, not the notebook JSON).

Usage: python notebooks/make_colab_notebook.py
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

INTRO = """# Phishing e-mail detection — GPU training on Colab
1. **Runtime → Change runtime type → T4 GPU.**
2. The repository is private: add a GitHub token (read access to `mubakli/phishing-email-detection`) as the
   Colab secret **`GH_TOKEN`** (key icon in the left sidebar) and switch on *Notebook access*.
3. **Runtime → Run all.** The first cell asks for Google Drive access once; after that the run needs no input.

Every finished run is backed up to `MyDrive/phishing_runs/`. If the session disconnects, just *Run all*
again: finished runs are restored from Drive and skipped. At the end, `MyDrive/phishing_runs/phishing_training.zip`
contains all results and the main model weights."""

SETUP = '''import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from google.colab import drive

assert torch.cuda.is_available(), "No GPU: Runtime -> Change runtime type -> T4 GPU, then Run all again."
print("GPU:", torch.cuda.get_device_name(0))
drive.mount("/content/drive")  # asked up front, so the long run is never blocked by this prompt

REPO_SLUG = "mubakli/phishing-email-detection"
REPO_DIR = Path("/content/phishing-email-detection")
BACKUP = Path("/content/drive/MyDrive/phishing_runs")
BACKUP.mkdir(parents=True, exist_ok=True)


def run(*args, cwd=None):
    """Run a command and stream its output live into the cell; stop the notebook if it fails."""
    proc = subprocess.Popen([str(a) for a in args], cwd=cwd or REPO_DIR, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        print(line, end="", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"Command failed (exit {proc.returncode}): {' '.join(map(str, args))}")'''

CLONE = '''from google.colab import userdata

token = (userdata.get("GH_TOKEN") or "").strip()
assert token, "Add your GitHub token as the Colab secret GH_TOKEN and enable notebook access."
url = f"https://{token}@github.com/{REPO_SLUG}.git"
env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}


def git(*args, cwd=None):
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, env=env)
    assert r.returncode == 0, f"git {args[0]} failed: " + r.stderr.replace(token, "***")  # never print the token
    return r.stdout


if REPO_DIR.exists():  # rerun in the same runtime: get the latest code, discard generated changes
    git("fetch", "-q", url, "main", cwd=REPO_DIR)
    git("reset", "--hard", "-q", "FETCH_HEAD", cwd=REPO_DIR)
else:
    git("clone", "-q", url, str(REPO_DIR))
    git("remote", "set-url", "origin", f"https://github.com/{REPO_SLUG}.git", cwd=REPO_DIR)
del token, url
print("Code version:", git("log", "--oneline", "-1", cwd=REPO_DIR))'''

INSTALL = '''run(sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt")
import importlib.metadata as md

for pkg in ("torch", "transformers", "datasketch", "pandas", "scikit-learn"):
    print(f"{pkg:13s}", md.version(pkg))'''

DATA = '''from kagglehub import dataset_download
import yaml

data_config = yaml.safe_load((REPO_DIR / "configs/data.yaml").read_text())
raw_dir = dataset_download(f"{data_config['kaggle_dataset']}/versions/{data_config['kaggle_version']}")
run(sys.executable, "scripts/prepare_data.py", "--raw-dir", raw_dir)  # stops if checksums differ

# The regenerated split files must be identical to the committed ones (same rows for every model).
split_files = [f"data/splits/{name}_ids.txt" for name in ("train", "val", "test")]
run("git", "diff", "--exit-code", "--stat", "HEAD", "--", *split_files)
print("OK: regenerated split IDs match the repository.")'''

TRAIN = '''RUNS = [  # fast runs first, so something is always ready for the slides
    "bilstm", "xs_train_nazario_bilstm", "xs_train_nigerian_bilstm", "xs_holdout_ceas_bilstm",
    "distilbert", "xs_train_nazario_distilbert", "xs_train_nigerian_distilbert", "xs_holdout_ceas_distilbert",
]
WEIGHT_FILES = {  # only the main runs' weights are needed (demo); cross-source weights are deleted
    "bilstm": ["model.pt", "vocab.json"],
    "distilbert": ["config.json", "model.safetensors"],
}


def finished_on_drive(run_name):
    if not (BACKUP / "results" / run_name / "metrics_test.json").is_file():
        return False
    return all((BACKUP / "models" / run_name / f).is_file() for f in WEIGHT_FILES.get(run_name, []))


for run_name in RUNS:
    if finished_on_drive(run_name):
        print(f"[skip] {run_name}: already finished, restoring from Drive")
        shutil.copytree(BACKUP / "results" / run_name, REPO_DIR / "results" / run_name, dirs_exist_ok=True)
        if run_name in WEIGHT_FILES:
            shutil.copytree(BACKUP / "models" / run_name, REPO_DIR / "models" / run_name, dirs_exist_ok=True)
        continue
    model_type = "distilbert" if "distilbert" in run_name else "bilstm"
    print(f"\\n========== [train] {run_name} ==========")
    run(sys.executable, f"scripts/train_{model_type}.py", "--config", f"configs/{run_name}.yaml")
    # Weights first, results last: metrics_test.json on Drive marks a run as completely backed up.
    if run_name in WEIGHT_FILES:
        shutil.copytree(REPO_DIR / "models" / run_name, BACKUP / "models" / run_name, dirs_exist_ok=True)
    elif (REPO_DIR / "models" / run_name).exists():
        shutil.rmtree(REPO_DIR / "models" / run_name)  # free disk
    shutil.copytree(REPO_DIR / "results" / run_name, BACKUP / "results" / run_name, dirs_exist_ok=True)
    print(f"[saved to Drive] {run_name}")

run(sys.executable, "scripts/make_summary.py")
print((REPO_DIR / "results/summary.md").read_text())'''

EXPORT = '''from zipfile import ZIP_DEFLATED, ZipFile

ARCHIVE = Path("/content/phishing_training.zip")
for run_name, files_needed in WEIGHT_FILES.items():
    for f in files_needed:
        assert (REPO_DIR / "models" / run_name / f).is_file(), f"missing models/{run_name}/{f}"
folders = [REPO_DIR / "results", *(REPO_DIR / "models" / r for r in WEIGHT_FILES)]
with ZipFile(ARCHIVE, mode="w", compression=ZIP_DEFLATED) as archive:
    for folder in folders:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(REPO_DIR))
print(f"{ARCHIVE} ({ARCHIVE.stat().st_size / 1e6:.0f} MB)")
print("Copied to Drive:", shutil.copy2(ARCHIVE, BACKUP / ARCHIVE.name))  # reliable copy first

try:  # browser download is a convenience; the Drive copy above is the one to use if this stalls
    from google.colab import files
    files.download(str(ARCHIVE))
except Exception as exc:
    print("Browser download failed, use MyDrive/phishing_runs/phishing_training.zip instead:", exc)'''


def main() -> None:
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell(INTRO),
        new_code_cell(SETUP),
        new_markdown_cell("## Get the code (private repo, token from Colab secrets)"),
        new_code_cell(CLONE),
        new_markdown_cell("## Install the missing packages (preinstalled torch/transformers are kept)"),
        new_code_cell(INSTALL),
        new_markdown_cell("## Prepare the data and verify the split IDs"),
        new_code_cell(DATA),
        new_markdown_cell("## Train BiLSTM and DistilBERT: main + cross-source runs (~45–90 min on a T4)"),
        new_code_cell(TRAIN),
        new_markdown_cell("## Export results and main model weights"),
        new_code_cell(EXPORT),
    ]
    nb.metadata = {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                   "language_info": {"name": "python"}}
    nbformat.validate(nb)
    out = Path(__file__).with_name("colab_train.ipynb")
    nbformat.write(nb, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
