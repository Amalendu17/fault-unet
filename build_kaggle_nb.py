"""Assemble kaggle/faultseg_train_kaggle.ipynb from the tested local modules.

Also writes kaggle/_cells.py (all code cells concatenated) for local smoke tests.
"""
import json
import os

synth = open("fseg/synth.py").read()
synth = synth[synth.index("FINE = 4"):]
model = open("fseg/model.py").read()
model = model[model.index("def _block"):model.index("def load_model")].rstrip() + "\n"

MD_INTRO = """# Fault segmentation 3D U-Net - GPU training

Trains a faultSeg-style 3D U-Net (Wu et al., 2019) on synthetic faulted seismic cubes
generated on the fly, and scores it on six held-out faultSeg validation cubes.

**Before running**
1. Settings panel: **Accelerator = GPU** (T4 or P100), **Internet = On** (needed to clone the faultSeg repo).
2. Use **Save Version -> Save & Run All (Commit)** so it runs in the background for the whole session.

**Budget.** Training is scheduled by wall-clock time, not step count: `TOTAL_HOURS` is the
whole training budget and `SESSION_HOURS` is how long one Kaggle session may run.
With the defaults (28 h total, 11 h per session) it takes three sessions.

**Resuming in the next session.** When a session ends, its output holds `last.pt`.
Open the notebook again, **Add Input -> Notebook Output Files -> the previous version of this notebook**,
then Save & Run All again. The notebook finds `last.pt` under `/kaggle/input` and continues.
When several are attached it picks the one with the most training time.

**Result.** `best.pt` in the output is the model with the best held-out F1 (about 6 MB).
Download it to run prediction on your own seismic volume.
"""

CONFIG = '''import csv, glob, math, os, subprocess, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage as ndi

# ---- settings (environment variables override, used for local smoke tests) ----
CUBE = int(os.environ.get("CUBE", 128))            # training cube size (multiple of 8)
BATCH = int(os.environ.get("BATCH", 4))            # cubes per step; lower to 2 if out of memory
BASE = int(os.environ.get("BASE", 16))             # features in the first level (faultSeg uses 16)
TOTAL_HOURS = float(os.environ.get("TOTAL_HOURS", 28))      # whole training budget
SESSION_HOURS = float(os.environ.get("SESSION_HOURS", 11))  # stop this session after this long
EVAL_MINUTES = float(os.environ.get("EVAL_MINUTES", 30))    # validate + checkpoint this often
LR = float(os.environ.get("LR", 1e-3))
WU_MIX = float(os.environ.get("WU_MIX", 0.25))     # share of training cubes taken from faultSeg cubes 6-19
WORKERS = int(os.environ.get("WORKERS", 4))        # CPU processes generating synthetic cubes
VAL_CUBES = 6                                      # faultSeg cubes 0-5 are never trained on
FS = os.environ.get("FAULTSEG_DIR", "/tmp/faultSeg")
OUT = os.environ.get("OUT_DIR", "/kaggle/working")
INPUT = os.environ.get("INPUT_DIR", "/kaggle/input")

os.makedirs(OUT, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device", device, torch.cuda.get_device_name(0) if device == "cuda" else "")
if device != "cuda":
    print("WARNING: no GPU found - switch the accelerator on in the notebook settings")
'''

DATA = '''# ---- faultSeg validation cubes (20 synthetic cubes with labels and the authors' predictions) ----
if not os.path.exists(os.path.join(FS, "data", "validation", "seis")):
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/xinwucwp/faultSeg.git", FS], check=True)
VAL = os.path.join(FS, "data", "validation")


def load_wu(k, n=128):
    """(seismic, fault) for cube k, axis order (z, y, x) with z vertical, seismic z-scored."""
    s = np.fromfile(os.path.join(VAL, "seis", f"{k}.dat"), dtype=np.single).reshape(n, n, n).T
    f = np.fromfile(os.path.join(VAL, "fault", f"{k}.dat"), dtype=np.single).reshape(n, n, n).T
    s = (s - s.mean()) / s.std()
    return np.ascontiguousarray(s), np.ascontiguousarray(f)


def f1_table(prob, truth, thresholds=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)):
    """Voxel-wise F1 at each threshold. prob and truth are flat arrays."""
    out = {}
    for t in thresholds:
        b = prob > t
        tp = float((b & truth).sum())
        out[t] = 2 * tp / max(float(b.sum()) + float(truth.sum()), 1.0)
    return out


val = [load_wu(k) for k in range(VAL_CUBES)]
extra = [load_wu(k) for k in range(VAL_CUBES, 20)] if WU_MIX > 0 else []
truth = np.concatenate([f.ravel() > 0.5 for _, f in val])

# reference: the faultSeg authors' own predictions on the same held-out cubes
ref = np.concatenate([np.fromfile(os.path.join(VAL, "predict", f"{k}.dat"), dtype=np.single)
                      .reshape(128, 128, 128).T.ravel() for k in range(VAL_CUBES)])
ref_f1 = f1_table(ref, truth)
REF_BEST = max(ref_f1.values())
print("faultSeg reference F1 by threshold:", {t: round(v, 3) for t, v in ref_f1.items()})
print(f"faultSeg reference: F1 {ref_f1[0.5]:.3f} at 0.5, best {REF_BEST:.3f}")
'''

SYNTH_HEAD = '''# ---- synthetic faulted seismic generator (CPU, numpy) ----
# A layered impedance log is folded, cut by planar faults with varying slip, turned into
# reflectivity, convolved with a Ricker wavelet and contaminated with band-limited noise.
# Everything is a backward coordinate mapping, so no 3D resampling is needed.
'''

LOADER = '''class Cubes(torch.utils.data.IterableDataset):
    """Endless stream of (seismic, label) training cubes."""

    def __init__(self, extra):
        self.extra = extra

    def __iter__(self):
        rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
        while True:
            if self.extra and rng.random() < WU_MIX:
                s, f = self.extra[rng.integers(len(self.extra))]
                o = rng.integers(0, s.shape[0] - CUBE + 1, 3)
                sl = tuple(slice(int(a), int(a) + CUBE) for a in o)
                s, f = s[sl], f[sl]
                s = (s - s.mean()) / (s.std() + 1e-6)
            else:
                s, f = make_cube(CUBE, rng)
            s, f = augment(s, f, rng)
            yield torch.from_numpy(s)[None], torch.from_numpy(f)[None]


loader = torch.utils.data.DataLoader(Cubes(extra), batch_size=BATCH, num_workers=WORKERS,
                                     pin_memory=device == "cuda")
batches = iter(loader)
t = time.time()
xb, yb = next(batches)
print("first batch", tuple(xb.shape), f"{time.time() - t:.1f}s, fault fraction {yb.mean():.4f}")
'''

MODEL_HEAD = '''# ---- 3D U-Net: faultSeg layout (3 pooling levels, 16-32-64-128 features) plus GroupNorm ----
'''

TRAIN = '''model = FaultUNet(BASE, norm=True).to(device)
opt = torch.optim.Adam(model.parameters(), LR)
use_amp = device == "cuda"
scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
step, prev_elapsed, best, history = 0, 0.0, -1.0, []

# ---- resume from the most-trained last.pt among attached inputs or this output folder ----
cands = glob.glob(os.path.join(INPUT, "**", "last.pt"), recursive=True) + \\
        glob.glob(os.path.join(OUT, "last.pt"))
loaded = None
for path in cands:
    ck = torch.load(path, map_location="cpu")
    if loaded is None or ck["elapsed"] > loaded[1]["elapsed"]:
        loaded = (path, ck)
if loaded:
    path, ck = loaded
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    scaler.load_state_dict(ck["scaler"])
    step, prev_elapsed, best, history = ck["step"], ck["elapsed"], ck["best"], ck["history"]
    if best >= 0:
        bp = os.path.join(os.path.dirname(path), "best.pt")
        if os.path.exists(bp) and os.path.abspath(bp) != os.path.abspath(os.path.join(OUT, "best.pt")):
            torch.save(torch.load(bp, map_location="cpu"), os.path.join(OUT, "best.pt"))
    print(f"resumed from {path}: step {step}, {prev_elapsed / 3600:.2f} h trained, best F1 {best:.3f}")
else:
    print("starting from scratch")


def loss_fn(logit, y):
    bce = F.binary_cross_entropy_with_logits(logit, y)
    pr = torch.sigmoid(logit)
    dice = 1 - (2 * (pr * y).sum() + 1) / (pr.sum() + y.sum() + 1)
    return bce + dice


@torch.no_grad()
def predict_val():
    model.eval()
    out = []
    for s, _ in val:
        x = torch.from_numpy(s)[None, None].to(device)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
            logit = model(x)
        out.append(torch.sigmoid(logit.float())[0, 0].cpu().numpy())
    model.train()
    return out


def checkpoint(elapsed, train_loss):
    global best
    tab = f1_table(np.concatenate([p.ravel() for p in predict_val()]), truth)
    bt = max(tab, key=tab.get)
    row = dict(step=step, hours=round(elapsed / 3600, 3), train_loss=round(train_loss, 4),
               f1_at_0p5=round(tab[0.5], 4), f1_best=round(tab[bt], 4), best_threshold=bt)
    history.append(row)
    print(f"== {row['hours']:.2f} h step {step}: loss {train_loss:.4f}  F1@0.5 {tab[0.5]:.3f}  "
          f"best F1 {tab[bt]:.3f} at {bt}  (faultSeg reference {REF_BEST:.3f})", flush=True)
    if tab[bt] > best:
        best = tab[bt]
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, os.path.join(OUT, "best.pt"))
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                "step": step, "elapsed": elapsed, "best": best, "history": history},
               os.path.join(OUT, "last.pt"))
    with open(os.path.join(OUT, "history.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        w.writeheader()
        w.writerows(history)


# ---- training loop: cosine learning rate over the TOTAL_HOURS budget ----
t0, last_eval, losses = time.time(), time.time(), []
finished = prev_elapsed >= TOTAL_HOURS * 3600
while not finished:
    sess = time.time() - t0
    elapsed = prev_elapsed + sess
    frac = elapsed / (TOTAL_HOURS * 3600)
    if frac >= 1 or sess >= SESSION_HOURS * 3600:
        break
    lr = LR * min(1.0, (step + 1) / 500) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * frac)))
    for g in opt.param_groups:
        g["lr"] = lr
    x, y = next(batches)
    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
    with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
        logit = model(x)
    loss = loss_fn(logit.float(), y)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    scaler.step(opt)
    scaler.update()
    step += 1
    losses.append(loss.item())
    if step % 50 == 0:
        print(f"step {step} loss {np.mean(losses[-50:]):.4f} lr {lr:.2e} "
              f"{sess / max(len(losses), 1):.2f}s/step  {elapsed / 3600:.2f}/{TOTAL_HOURS:g} h", flush=True)
    if time.time() - last_eval >= EVAL_MINUTES * 60:
        checkpoint(prev_elapsed + time.time() - t0, float(np.mean(losses[-200:])))
        last_eval = time.time()

if losses and (not history or history[-1]["step"] != step):
    checkpoint(prev_elapsed + time.time() - t0, float(np.mean(losses[-200:])))
total = prev_elapsed + (time.time() - t0 if losses else 0)
print(f"session over: {total / 3600:.2f} of {TOTAL_HOURS:g} h used, best held-out F1 {best:.3f}, "
      f"faultSeg reference {REF_BEST:.3f}")
print("TRAINING COMPLETE" if total >= TOTAL_HOURS * 3600 * 0.999 else
      "NOT FINISHED: attach this version's output as input and run again to continue")
'''

REPORT = '''# ---- curves and a visual check on one held-out cube, using the best model ----
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(14, 4))
h = [r["hours"] for r in history]
ax[0].plot(h, [r["train_loss"] for r in history])
ax[0].set_xlabel("training hours"), ax[0].set_ylabel("training loss")
ax[1].plot(h, [r["f1_at_0p5"] for r in history], label="F1 at 0.5")
ax[1].plot(h, [r["f1_best"] for r in history], label="F1 at best threshold")
ax[1].axhline(REF_BEST, color="k", ls="--", label="faultSeg reference (best threshold)")
ax[1].set_xlabel("training hours"), ax[1].set_ylabel("held-out F1"), ax[1].legend()
fig.savefig(os.path.join(OUT, "curves.png"), dpi=90, bbox_inches="tight")

model.load_state_dict(torch.load(os.path.join(OUT, "best.pt"), map_location=device))
pred = predict_val()
k, j = 2, 64
s, f = val[k]
r = ref.reshape(VAL_CUBES, 128, 128, 128)[k]
fig, ax = plt.subplots(1, 4, figsize=(20, 5))
for a, img, title, kw in [(ax[0], s[:, j], "seismic", dict(cmap="gray", vmin=-2.5, vmax=2.5)),
                          (ax[1], f[:, j], "true faults", dict(cmap="gray_r", vmin=0, vmax=1)),
                          (ax[2], pred[k][:, j], "this model", dict(cmap="gray_r", vmin=0, vmax=1)),
                          (ax[3], r[:, j], "faultSeg authors", dict(cmap="gray_r", vmin=0, vmax=1))]:
    a.imshow(img, **kw), a.set_title(f"{title} (held-out cube {k})"), a.axis("off")
fig.savefig(os.path.join(OUT, "example.png"), dpi=90, bbox_inches="tight")
print("files in", OUT, sorted(os.listdir(OUT)))
'''

code_cells = [CONFIG, DATA, SYNTH_HEAD + synth, LOADER, MODEL_HEAD + model, TRAIN, REPORT]


def cell(kind, src):
    c = {"cell_type": kind, "metadata": {}, "source": src.rstrip("\n").splitlines(keepends=True)}
    if kind == "code":
        c.update(outputs=[], execution_count=None)
    return c


nb = {"cells": [cell("markdown", MD_INTRO)] + [cell("code", c) for c in code_cells],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 4}
os.makedirs("kaggle", exist_ok=True)
json.dump(nb, open("kaggle/faultseg_train_kaggle.ipynb", "w"), indent=1)
open("kaggle/_cells.py", "w").write("\n\n".join(code_cells))
print("wrote kaggle/faultseg_train_kaggle.ipynb with", len(nb["cells"]), "cells")
