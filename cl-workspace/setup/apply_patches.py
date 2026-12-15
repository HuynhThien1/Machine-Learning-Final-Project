"""
Group 14 - patches so CCLIS, Co2L and Mammoth run on Colab/Kaggle for all 3 datasets.

Usage:  python setup/apply_patches.py --code_dir code
Idempotent: every patched spot carries the marker "[g14-patch]", so running it twice is safe.

What it changes (only what is needed to run; the methods themselves are untouched):
  CCLIS + Co2L
    1. tensorboard_logger crashes with protobuf >= 4  -> force the pure-python protobuf backend.
    2. --syncBN needs NVIDIA apex (not on Colab)       -> skip syncBN with a warning when apex is missing
                                                          (syncBN only matters for multi-GPU anyway).
    3. torch >= 2.6 defaults torch.load(weights_only=True) and refuses checkpoints that store `opt`
                                                       -> pass weights_only=False.
    4. main_linear_buffer.py hard-codes data_folder='~/data/' -> add a --data_folder argument.
  Co2L only
    5. No CIFAR-100 support                             -> add it (5 tasks x 20 classes, same as CCLIS).
  Mammoth
    7. start-up imports every dataset file (some need open_clip + CLIP weights download)
                                                       -> skip dataset files that fail to import.
  All three
    8. Tiny-ImageNet loader needs ~14 GB RAM (Colab has ~12.7 GB) -> load shard by shard as uint8
       (same pixel values as before, ~1.2 GB).
    9. Mammoth: forward-transfer metric crashes at the end of a resumed run -> skip missing entries.
  CCLIS only (opt-in, default keeps the authors' behaviour)
    6. losses_negative_IS.py computes the current task as target_labels[-1] // 2, which is only right
       for 2 classes/task (CIFAR-10). New flag --fix_task_mask uses cls_per_task instead.
"""
import argparse
import os
import shutil
import sys

MARK = "[g14-patch]"


def patch_file(path, edits):
    with open(path, "r", encoding="utf-8", newline="") as f:
        raw = f.read()
    crlf = raw.count("\r\n") * 2 > raw.count("\n")  # keep the file's majority line ending
    txt = raw.replace("\r\n", "\n")
    changed = False
    for old, new, *mode in edits:
        if new in txt:
            continue  # already applied
        if old not in txt:
            sys.exit(f"[ERROR] pattern not found in {path}:\n---\n{old}\n---")
        if mode == ['all']:
            txt = txt.replace(old, new)
            changed = True
            continue
        if txt.count(old) != 1:
            sys.exit(f"[ERROR] pattern not unique in {path}:\n---\n{old}\n---")
        txt = txt.replace(old, new)
        changed = True
    if changed:
        if crlf:
            txt = txt.replace("\n", "\r\n")
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(txt)
    print(("patched  " if changed else "ok (already) ") + path)


# ---------------------------------------------------------------- common edits
TBL_OLD = "import tensorboard_logger as tb_logger\n"
TBL_NEW = ("os.environ.setdefault('PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION', 'python')  # " + MARK + "\n"
           "import tensorboard_logger as tb_logger\n")

SYNC_OLD = "    if opt.syncBN:\n        model = apex.parallel.convert_syncbn_model(model)\n"
SYNC_NEW = ("    if opt.syncBN and 'apex' not in sys.modules:  # " + MARK + "\n"
            "        print('[warn] apex not installed -> --syncBN ignored (single GPU is fine)')\n"
            "    elif opt.syncBN:\n"
            "        model = apex.parallel.convert_syncbn_model(model)\n")

LOAD_UTIL_OLD = "    loaded = torch.load(save_file)\n"
LOAD_UTIL_NEW = "    loaded = torch.load(save_file, weights_only=False)  # " + MARK + "\n"

LOAD_LIN_OLD = "    ckpt = torch.load(opt.ckpt, map_location='cpu')\n"
LOAD_LIN_NEW = "    ckpt = torch.load(opt.ckpt, map_location='cpu', weights_only=False)  # " + MARK + "\n"

DF_ARG_OLD = ("    parser.add_argument('--logpt', type=str, default='',\n"
              "                        help='path to pre-trained model')\n")
DF_ARG_NEW = DF_ARG_OLD + ("    parser.add_argument('--data_folder', type=str, default='~/data/',  # " + MARK + "\n"
                           "                        help='dataset root (same as used in main.py)')\n")
DF_SET_OLD = "    opt.data_folder = '~/data/'\n"
DF_SET_NEW = "    # opt.data_folder now comes from --data_folder  " + MARK + "\n"


# Tiny-ImageNet: the 3 repos load 20 float32 shards (4.6 GB) and then copy them twice
# (np.array + np.concatenate) -> ~14 GB peak, more than Colab's ~12.7 GB RAM (process killed).
# Fix: read one shard at a time (mmap) and keep it as uint8 = exactly what __getitem__ computed
# per image (np.uint8(255 * img)), so every pixel fed to the model is unchanged. RAM: ~1.2 GB.
TINY_HELPER_OLD = "import numpy as np\n"
TINY_HELPER_NEW = ("import numpy as np\n"
                   "def _g14_load_uint8(path):  # " + MARK + " Tiny-ImageNet: load one shard as uint8\n"
                   "    return np.uint8(255 * np.load(path, mmap_mode='r'))\n")
TINY_EDITS = [
    (TINY_HELPER_OLD, TINY_HELPER_NEW),
    ("            self.data.append(np.load(", "            self.data.append(_g14_load_uint8("),
    ("        self.data = np.concatenate(np.array(self.data))\n",
     "        self.data = np.concatenate(self.data)  # " + MARK + " no extra copy\n"),
    ("Image.fromarray(np.uint8(255 * img))",
     "Image.fromarray(img if img.dtype == np.uint8 else np.uint8(255 * img))", "all"),
]


def patch_cclis(root):
    d = os.path.join(root, "CCLIS", "CCLIS")
    patch_file(os.path.join(d, "main.py"), [
        (TBL_OLD, TBL_NEW),
        (SYNC_OLD, SYNC_NEW),
        ("    parser.add_argument('--prefix', type=str, default='',\n",
         "    parser.add_argument('--fix_task_mask', action='store_true',  # " + MARK + "\n"
         "                        help='use cls_per_task instead of hard-coded 2 in ISSupCon task mask')\n"
         "    parser.add_argument('--prefix', type=str, default='',\n"),
    ])
    patch_file(os.path.join(d, "util.py"), [(LOAD_UTIL_OLD, LOAD_UTIL_NEW)])
    patch_file(os.path.join(d, "main_linear_buffer.py"), [
        (LOAD_LIN_OLD, LOAD_LIN_NEW), (DF_ARG_OLD, DF_ARG_NEW), (DF_SET_OLD, DF_SET_NEW)])
    # recent torch refuses Subset subclasses that override __getitem__ but not __getitems__
    patch_file(os.path.join(d, "datasets.py"), [
        ("        return super().__getitem__(idx) + (weight, index) \n",
         "        return super().__getitem__(idx) + (weight, index) \n"
         "\n"
         "    def __getitems__(self, indices):  # " + MARK + " needed by recent torch DataLoader\n"
         "        return [self.__getitem__(i) for i in indices]\n"),
    ])
    patch_file(os.path.join(d, "datasets.py"), TINY_EDITS)
    patch_file(os.path.join(d, "losses_negative_IS.py"), [
        ("        self.embedding_shape = embedding_shape\n",
         "        self.embedding_shape = embedding_shape\n"
         "        # " + MARK + " authors' code divides by 2 (= cls_per_task of CIFAR-10 only)\n"
         "        self.task_div = self.cls_per_task if getattr(opt, 'fix_task_mask', False) else 2\n"),
        ("        cur_task_mask_col = (task_all_labels != (target_labels[-1] // 2)).float()\n"
         "        cur_task_mask_row = (task_labels != (target_labels[-1] // 2)).float()\n",
         "        cur_task_mask_col = (task_all_labels != (target_labels[-1] // self.task_div)).float()  # " + MARK + "\n"
         "        cur_task_mask_row = (task_labels != (target_labels[-1] // self.task_div)).float()\n"),
    ])


def patch_co2l(root):
    d = os.path.join(root, "Co2L")
    patch_file(os.path.join(d, "main.py"), [
        (TBL_OLD, TBL_NEW),
        (SYNC_OLD, SYNC_NEW),
        ("choices=['cifar10', 'tiny-imagenet', 'path'], help='dataset')",
         "choices=['cifar10', 'tiny-imagenet', 'cifar100', 'path'], help='dataset')  # " + MARK),
        ("    elif opt.dataset == 'tiny-imagenet':\n"
         "        opt.n_cls = 200\n"
         "        opt.cls_per_task = 20\n"
         "        opt.size = 64\n"
         "    else:\n"
         "        pass\n",
         "    elif opt.dataset == 'tiny-imagenet':\n"
         "        opt.n_cls = 200\n"
         "        opt.cls_per_task = 20\n"
         "        opt.size = 64\n"
         "    elif opt.dataset == 'cifar100':  # " + MARK + "\n"
         "        opt.n_cls = 100\n"
         "        opt.cls_per_task = 20\n"
         "        opt.size = 32\n"
         "    else:\n"
         "        pass\n"),
        # replay-sample selection
        ("        val_targets = val_dataset.targets\n"
         "\n"
         "    else:\n"
         "        raise ValueError('dataset not supported: {}'.format(opt.dataset))\n",
         "        val_targets = val_dataset.targets\n"
         "\n"
         "    elif opt.dataset == 'cifar100':  # " + MARK + "\n"
         "        subset_indices = []\n"
         "        val_dataset = datasets.CIFAR100(root=opt.data_folder,\n"
         "                                         transform=val_transform,\n"
         "                                         download=True)\n"
         "        val_targets = np.array(val_dataset.targets)\n"
         "\n"
         "    else:\n"
         "        raise ValueError('dataset not supported: {}'.format(opt.dataset))\n"),
        # normalisation (same values as CCLIS)
        ("        std = (0.2770, 0.2691, 0.2821)\n"
         "    elif opt.dataset == 'path':\n",
         "        std = (0.2770, 0.2691, 0.2821)\n"
         "    elif opt.dataset == 'cifar100':  # " + MARK + "\n"
         "        mean = (0.5153, 0.4961, 0.4497)\n"
         "        std = (0.2608, 0.2551, 0.2779)\n"
         "    elif opt.dataset == 'path':\n"),
        # training subset
        ("    elif opt.dataset == 'path':\n"
         "        train_dataset = datasets.ImageFolder(root=opt.data_folder,\n",
         "    elif opt.dataset == 'cifar100':  # " + MARK + "\n"
         "        subset_indices = []\n"
         "        _train_dataset = datasets.CIFAR100(root=opt.data_folder,\n"
         "                                         transform=TwoCropTransform(train_transform),\n"
         "                                         download=True)\n"
         "        for tc in target_classes:\n"
         "            subset_indices += np.where(np.array(_train_dataset.targets) == tc)[0].tolist()\n"
         "\n"
         "        subset_indices += replay_indices\n"
         "\n"
         "        train_dataset =  Subset(_train_dataset, subset_indices)\n"
         "        print('Dataset size: {}'.format(len(subset_indices)))\n"
         "        uk, uc = np.unique(np.array(_train_dataset.targets)[subset_indices], return_counts=True)\n"
         "        print(uc[np.argsort(uk)])\n"
         "\n"
         "    elif opt.dataset == 'path':\n"
         "        train_dataset = datasets.ImageFolder(root=opt.data_folder,\n"),
    ])
    patch_file(os.path.join(d, "util.py"), [(LOAD_UTIL_OLD, LOAD_UTIL_NEW)])
    patch_file(os.path.join(d, "datasets.py"), TINY_EDITS)
    # main_ce_buffer.py of CCLIS == Co2L's + a CIFAR-100 branch -> reuse it
    src = os.path.join(root, "CCLIS", "CCLIS", "main_ce_buffer.py")
    dst = os.path.join(d, "main_ce_buffer.py")
    with open(dst, encoding="utf-8") as f:
        has100 = "CIFAR100" in f.read()
    if not has100:
        shutil.copyfile(dst, dst + ".orig")
        shutil.copyfile(src, dst)
        print("patched  " + dst + " (copied CIFAR-100-aware version from CCLIS)")
    else:
        print("ok (already) " + dst)
    patch_file(os.path.join(d, "main_linear_buffer.py"), [
        (LOAD_LIN_OLD, LOAD_LIN_NEW), (DF_ARG_OLD, DF_ARG_NEW), (DF_SET_OLD, DF_SET_NEW),
        ("choices=['cifar10', 'tiny-imagenet'], help='dataset')",
         "choices=['cifar10', 'tiny-imagenet', 'cifar100'], help='dataset')  # " + MARK),
        ("        opt.n_cls = 200\n"
         "        opt.cls_per_task = 20\n"
         "        opt.size = 64\n"
         "    else:\n",
         "        opt.n_cls = 200\n"
         "        opt.cls_per_task = 20\n"
         "        opt.size = 64\n"
         "    elif opt.dataset == 'cifar100':  # " + MARK + "\n"
         "        opt.n_cls = 100\n"
         "        opt.cls_per_task = 20\n"
         "        opt.size = 32\n"
         "    else:\n"),
    ])


def patch_mammoth(root):
    # Mammoth imports EVERY dataset file at start-up; some need open_clip and download CLIP
    # weights (~600 MB) just to be imported. We only need seq-cifar10/100 and seq-tinyimg,
    # so a dataset file that fails to import is skipped with a warning instead of crashing.
    d = os.path.join(root, "mammoth")
    patch_file(os.path.join(d, "datasets", "__init__.py"), [
        ("    if file.endswith('.py') and file != '__init__.py':\n"
         "        importlib.import_module(f'datasets.{file[:-3]}')\n",
         "    if file.endswith('.py') and file != '__init__.py':\n"
         "        try:  # " + MARK + "\n"
         "            importlib.import_module(f'datasets.{file[:-3]}')\n"
         "        except Exception as _e:\n"
         "            print(f'[skip dataset {file}: {type(_e).__name__}]')\n"),
    ])
    patch_file(os.path.join(d, "datasets", "seq_tinyimagenet.py"), TINY_EDITS)
    # Resuming from a checkpoint (--loadcheck/--start_from) skips the "random model" evaluations of the
    # earlier tasks, then forward_transfer() indexes them and crashes at the very end of the run.
    # We do not report forward transfer: skip the missing entries instead of crashing.
    patch_file(os.path.join(d, "utils", "metrics.py"), [
        ("    for i in range(1, n_tasks):\n"
         "        li.append(results[i - 1][i] - random_results[i][0])\n",
         "    for i in range(1, n_tasks):\n"
         "        if i >= len(random_results) or i >= len(results[i - 1]):  # " + MARK + " resumed run\n"
         "            continue\n"
         "        li.append(results[i - 1][i] - random_results[i][0])\n"),
    ])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--code_dir", default="code")
    a = ap.parse_args()
    patch_cclis(a.code_dir)
    patch_co2l(a.code_dir)
    patch_mammoth(a.code_dir)
    print("done.")
