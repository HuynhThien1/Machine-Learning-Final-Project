"""
Download the 3 datasets ONCE into a shared folder that all 4 methods read:

  DATA/CIFAR10/cifar-10-batches-py     <- CCLIS/Co2L --data_folder DATA/CIFAR10,  Mammoth --base_path DATA/
  DATA/CIFAR100/cifar-100-python       <- CCLIS/Co2L --data_folder DATA/CIFAR100
  DATA/TINYIMG/processed/*.npy         <- CCLIS/Co2L --data_folder DATA/TINYIMG

The folder names are the ones Mammoth uses, so Mammoth finds the same files.
Tiny-ImageNet is the pre-processed .npy version (20 shards, 64x64, values in [0,1]) that
CCLIS, Co2L and Mammoth all expect; it is fetched with Mammoth's own downloader
(Hugging Face `aimagelab-ta/tinyimg`, OneDrive fallback).

Usage:  python setup/prepare_data.py --data DATA --mammoth code/mammoth [--only cifar10 cifar100 tiny]
"""
import argparse
import os
import sys

import numpy as np


def cifar(data, which):
    from torchvision import datasets
    cls = datasets.CIFAR10 if which == "cifar10" else datasets.CIFAR100
    root = os.path.join(data, "CIFAR10" if which == "cifar10" else "CIFAR100")
    tr = cls(root=root, train=True, download=True)
    te = cls(root=root, train=False, download=True)
    n_cls = len(set(tr.targets))
    print(f"[{which}] train {len(tr)}  test {len(te)}  classes {n_cls}  -> {root}")
    assert len(tr) == 50000 and len(te) == 10000


def tiny(data, mammoth_dir):
    root = os.path.join(data, "TINYIMG")
    os.makedirs(root, exist_ok=True)
    sys.path.insert(0, os.path.abspath(mammoth_dir))
    cwd = os.getcwd()
    os.chdir(mammoth_dir)  # mammoth expects to run from its own folder
    try:
        from datasets.seq_tinyimagenet import TinyImagenet
        tr = TinyImagenet(root, train=True, download=True)
        te = TinyImagenet(root, train=False, download=True)
    finally:
        os.chdir(cwd)
    print(f"[tiny] train {len(tr)} {tr.data.shape}  val {len(te)}  classes {len(np.unique(tr.targets))}  -> {root}")
    assert len(np.unique(tr.targets)) == 200


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--mammoth", default="code/mammoth")
    ap.add_argument("--only", nargs="*", default=["cifar10", "cifar100", "tiny"])
    a = ap.parse_args()
    a.data = os.path.abspath(a.data)
    os.makedirs(a.data, exist_ok=True)
    for name in a.only:
        if name in ("cifar10", "cifar100"):
            cifar(a.data, name)
        elif name in ("tiny", "tiny-imagenet"):
            tiny(a.data, a.mammoth)
    print("all datasets ready in", a.data)
