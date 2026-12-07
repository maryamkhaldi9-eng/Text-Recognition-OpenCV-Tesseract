#!/usr/bin/env python3
"""
Download the ICDAR 2019 SROIE receipt dataset (626 labelled training receipts)
into data/sroie/ using git (sparse checkout of the dataset folder only, ~345 MB).

    python scripts/download_sroie.py

Source repository (MIT licence): https://github.com/zzzDavid/ICDAR-2019-SROIE
Original dataset: ICDAR 2019 Robust Reading Challenge on Scanned Receipts OCR and
Information Extraction, https://rrc.cvc.uab.es/?ch=13
Alternative (Kaggle, needs login): https://www.kaggle.com/datasets/urbikn/sroie-datasetv2

Equivalent manual commands:
    git clone --depth 1 --filter=blob:none --sparse https://github.com/zzzDavid/ICDAR-2019-SROIE tmp_sroie
    cd tmp_sroie && git sparse-checkout set data && cd ..
    move/rename tmp_sroie/data  ->  data/sroie
"""
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "https://github.com/zzzDavid/ICDAR-2019-SROIE"
DEST = os.path.join(ROOT, "data", "sroie")
TMP = os.path.join(ROOT, "data", "_sroie_tmp")


def run(cmd, cwd=None):
    print("$", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


if __name__ == "__main__":
    if os.path.isdir(os.path.join(DEST, "img")) and len(os.listdir(os.path.join(DEST, "img"))) > 600:
        print("SROIE already present in", DEST)
        sys.exit(0)
    if shutil.which("git") is None:
        sys.exit("git is required (https://git-scm.com/downloads)")
    shutil.rmtree(TMP, ignore_errors=True)
    run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO, TMP])
    run(["git", "sparse-checkout", "set", "data"], cwd=TMP)
    shutil.rmtree(DEST, ignore_errors=True)
    shutil.move(os.path.join(TMP, "data"), DEST)
    shutil.rmtree(TMP, ignore_errors=True)
    n = len(os.listdir(os.path.join(DEST, "img")))
    print(f"Done: {n} receipt images in {DEST}")
