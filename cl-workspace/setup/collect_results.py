"""
Collect every finished (or partly finished) run in RUNS/full/ into one comparison table.

    python setup/collect_results.py --runs RUNS            -> prints the table, writes RUNS/results_table.{md,csv}

Metrics (after the last task, in %):
  Class-IL  accuracy on all classes seen so far, no task id given
  Task-IL   accuracy when the task id is given (prediction restricted to that task's classes)
  Forgetting (Class-IL) average over old tasks j of  max_{t<T-1} acc_j(t) - acc_j(T-1)

Where the numbers come from:
  CCLIS / Co2L : linear evaluation files acc_buffer_{t}.txt (one per task t, written by main_linear_buffer.py:
                 line 2 = "Class-IL Task-IL", then one accuracy per seen class). Forgetting needs LIN_ALL=1.
  ER/DER/DER++ : Mammoth's results/{class-il,task-il}/<dataset>/<model>/logs.pyd (last line).
"""
import argparse
import csv
import glob
import os
import re

N_TASKS = {"cifar10": 5, "cifar100": 5, "tiny-imagenet": 10}
CLS_PER_TASK = {"cifar10": 2, "cifar100": 20, "tiny-imagenet": 20}
MM_NAME = {"cifar10": "seq-cifar10", "cifar100": "seq-cifar100", "tiny-imagenet": "seq-tinyimg"}
# Numbers reported in the CCLIS paper (AAAI 2024), Class-IL / Task-IL.
# Baseline rows of the paper's Table 1 can be added here by hand (keep the source in the report).
PAPER = {
    ("cclis", "cifar10", 200): (74.95, 96.20), ("cclis", "cifar10", 500): (78.57, 96.18),
    ("cclis", "cifar100", 200): (42.39, 72.93), ("cclis", "cifar100", 500): (46.08, 74.51),
    ("cclis", "tiny-imagenet", 200): (16.13, 48.29), ("cclis", "tiny-imagenet", 500): (22.88, 57.04),
}
ORDER = ["er", "der", "derpp", "co2l", "cclis"]
NICE = {"er": "ER", "der": "DER", "derpp": "DER++", "co2l": "Co2L", "cclis": "CCLIS"}


def read_contrastive(run, ds):
    T, C = N_TASKS[ds], CLS_PER_TASK[ds]
    files = {}
    for f in glob.glob(os.path.join(run, "work", "**", "acc_buffer_*.txt"), recursive=True):
        t = int(re.search(r"acc_buffer_(\d+)\.txt$", f).group(1))
        files[t] = f
    if not files:
        return None
    per_task = {}  # eval time t -> list of per-task Class-IL accuracies
    last = max(files)
    cil = til = None
    for t, f in sorted(files.items()):
        lines = [l.strip() for l in open(f) if l.strip()]
        a, b = (float(x) for x in lines[1].split()[:2])
        cls_acc = [float(x) for x in lines[2:]]
        per_task[t] = [sum(cls_acc[j * C:(j + 1) * C]) / C for j in range(len(cls_acc) // C)]
        if t == last:
            cil, til = a, b
    forg = None
    if last == T - 1 and all(t in per_task for t in range(T)):
        drops = [max(per_task[t][j] for t in range(j, T - 1)) - per_task[T - 1][j] for j in range(T - 1)]
        forg = sum(drops) / len(drops)
    return dict(tasks_done=last + 1, cil=cil, til=til, forgetting=forg)


def read_mammoth(run, ds, method):
    T = N_TASKS[ds]
    out = dict(tasks_done=0, cil=None, til=None, forgetting=None)
    for setting, key in (("class-il", "cil"), ("task-il", "til")):
        p = os.path.join(run, "results", setting, MM_NAME[ds], method, "logs.pyd")
        if not os.path.exists(p):
            continue
        line = [l for l in open(p) if l.strip()][-1]
        accs = {int(k): float(v) for k, v in re.findall(r"'accmean_task(\d+)': (?:np\.float\d*\()?([0-9.eE+-]+)", line)}
        if accs:
            out["tasks_done"] = max(out["tasks_done"], max(accs))
            out[key] = accs[max(accs)]
        m = re.search(r"'forgetting': (?:np\.float\d*\()?([0-9.eE+-]+)", line)
        if setting == "class-il" and m and max(accs or {0: 0}) == T:
            out["forgetting"] = float(m.group(1))
    return out if out["cil"] is not None else None


def fmt(x):
    return "" if x is None else f"{x:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="RUNS folder (the one that contains full/)")
    a = ap.parse_args()
    rows = []
    for run in sorted(glob.glob(os.path.join(a.runs, "full", "*_m*_s*"))):
        m = re.match(r"(cclis|co2l|er|der|derpp)_(cifar10|cifar100|tiny-imagenet)_m(\d+)_s(\d+)$", os.path.basename(run))
        if not m:
            continue
        method, ds, mem, seed = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        r = read_contrastive(run, ds) if method in ("cclis", "co2l") else read_mammoth(run, ds, method)
        if r is None:
            r = dict(tasks_done=0, cil=None, til=None, forgetting=None)
        paper = PAPER.get((method, ds, mem), (None, None))
        cfg = open(os.path.join(run, "config.txt")).read().strip() if os.path.exists(os.path.join(run, "config.txt")) else ""
        rows.append(dict(dataset=ds, buffer=mem, method=NICE[method], seed=seed,
                         status="done" if os.path.exists(os.path.join(run, "DONE")) else f"{r['tasks_done']}/{N_TASKS[ds]} tasks",
                         class_il=fmt(r["cil"]), task_il=fmt(r["til"]), forgetting=fmt(r["forgetting"]),
                         paper_class_il=fmt(paper[0]), paper_task_il=fmt(paper[1]),
                         epochs=" ".join(x for x in cfg.split() if x.startswith(("start_epoch", "epochs", "mm_epochs"))),
                         _order=(list(N_TASKS).index(ds), mem, ORDER.index(method), seed)))
    rows.sort(key=lambda r: r["_order"])
    cols = ["dataset", "buffer", "method", "seed", "status", "class_il", "task_il", "forgetting",
            "paper_class_il", "paper_task_il", "epochs"]
    head = ["Dataset", "Buffer", "Method", "Seed", "Status", "Class-IL", "Task-IL", "Forgetting",
            "Paper Class-IL", "Paper Task-IL", "Epochs"]
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    text = "\n".join(md)
    print(text if rows else "no runs found in " + os.path.join(a.runs, "full"))
    with open(os.path.join(a.runs, "results_table.md"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(a.runs, "results_table.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        for r in rows:
            w.writerow([r[c] for c in cols])


if __name__ == "__main__":
    main()
