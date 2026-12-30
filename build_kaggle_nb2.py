"""Assemble kaggle/faultseg_train_kaggle_v2.ipynb: continue the first model on the wider generator.

Also writes kaggle/_cells2.py (all code cells concatenated) for local smoke tests.
"""
import json
import os

import build_kaggle_nb as v1  # reuses the tested cells (re-writes the v1 notebook unchanged)

synth = open("fseg/synth2.py").read()
synth = synth[synth.index("FINE = 4"):]

MD_INTRO = """# Fault segmentation 3D U-Net - round 2: wider synthetic generator

Continues the model from the first notebook on a wider range of synthetic cubes: large-throw
faults that cut the whole cube, curved faults, sets of parallel and conjugate faults, faults that
die out upward, unfaulted sequences above an unconformity, chaotic intervals, bright and
transparent packages, depth-varying wavelets, gain stripes and dead-trace areas.
The loss also penalises missed faults a little more than false picks.

**Before running**
1. Settings panel: **Accelerator = GPU T4 x2**, **Internet = On**.
2. **Add Input -> Notebook Output Files -> the first notebook** (its output holds `best.pt`).
   This notebook starts from that model. Without it, it starts from scratch.
3. Check your remaining weekly GPU quota and set `TOTAL_HOURS` / `SESSION_HOURS` in the first
   code cell to a little less than what is left (default 7 h, in one session).
4. **Save Version -> Save & Run All (Commit)**.

**If it needs a second session:** attach *this* notebook's previous output as input and run again.
It continues from its own `last.pt`.

**Scores printed every 30 minutes**
- `old F1`: the six held-out faultSeg validation cubes (same score as the first notebook).
- `wide F1`: eight fixed cubes from the wider generator, never trained on.
- `best.pt` is chosen by the average of the two. `final.pt` is always the latest model.

**Result.** Download `best.pt` (and `final.pt`) from the Output tab.
"""

CONFIG = v1.CONFIG
for old, new in [('TOTAL_HOURS", 28)', 'TOTAL_HOURS", 7)'), ('SESSION_HOURS", 11)', 'SESSION_HOURS", 7)'),
                 ('"LR", 1e-3)', '"LR", 3e-4)'), ('"WU_MIX", 0.25)', '"WU_MIX", 0.15)')]:
    assert old in CONFIG, old
    CONFIG = CONFIG.replace(old, new)
CONFIG = CONFIG.replace('VAL_CUBES = 6 ', '''REUSE = int(os.environ.get("REUSE", 2))            # times each generated cube is used (the wider generator is slower)
MISS_WEIGHT = float(os.environ.get("MISS_WEIGHT", 0.65))   # 0.5 = missed and false picks cost the same; higher = find more
WIDE_VAL = int(os.environ.get("WIDE_VAL", 8))      # fixed cubes from the wider generator used only for scoring
VAL_CUBES = 6 ''')
assert "MISS_WEIGHT" in CONFIG

SYNTH_HEAD = '''# ---- wider synthetic faulted seismic generator (CPU, numpy) ----
# Backward coordinate mapping as before, with more fault styles and more of the
# things real volumes contain that are not faults.
'''

LOADER = '''class Cubes(torch.utils.data.IterableDataset):
    """Endless stream of (seismic, label) training cubes. Each worker keeps a small pool of
    generated cubes and draws from it, so every cube is used about REUSE times with
    different rotations, flips and polarity."""

    def __init__(self, extra):
        self.extra = extra

    def __iter__(self):
        rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
        pool = []
        while True:
            cube = make_cube(CUBE, rng)
            if len(pool) < 6:
                pool.append(cube)
            else:
                pool[int(rng.integers(len(pool)))] = cube
            for _ in range(REUSE):
                if self.extra and rng.random() < WU_MIX:
                    s, f = self.extra[rng.integers(len(self.extra))]
                    o = rng.integers(0, s.shape[0] - CUBE + 1, 3)
                    sl = tuple(slice(int(a), int(a) + CUBE) for a in o)
                    s, f = s[sl], f[sl]
                    s = (s - s.mean()) / (s.std() + 1e-6)
                else:
                    s, f = pool[int(rng.integers(len(pool)))]
                s, f = augment(s, f, rng)
                yield torch.from_numpy(s)[None], torch.from_numpy(f)[None]


# fixed scoring cubes from the wider generator (seeded, never used for training)
_vr = np.random.default_rng(20261229)
wide_val = [make_cube(128, _vr) for _ in range(WIDE_VAL)]
wide_truth = np.concatenate([f.ravel() > 0.5 for _, f in wide_val])
print("wide scoring cubes:", len(wide_val), f"fault fraction {wide_truth.mean():.4f}")

loader = torch.utils.data.DataLoader(Cubes(extra), batch_size=BATCH, num_workers=WORKERS,
                                     pin_memory=device == "cuda")
batches = iter(loader)
t = time.time()
xb, yb = next(batches)
print("first batch", tuple(xb.shape), f"{time.time() - t:.1f}s, fault fraction {yb.mean():.4f}")
'''

TRAIN = '''model = FaultUNet(BASE, norm=True).to(device)
opt = torch.optim.Adam(model.parameters(), LR)
use_amp = device == "cuda"
scaler = torch.amp.GradScaler(device, enabled=use_amp)
step, prev_elapsed, best, history = 0, 0.0, -1.0, []

# ---- resume from this notebook's own last.pt, else start from the first notebook's best.pt ----
loaded = None
for path in glob.glob(os.path.join(INPUT, "**", "last.pt"), recursive=True) + \\
        glob.glob(os.path.join(OUT, "last.pt")):
    ck = torch.load(path, map_location="cpu")
    if ck.get("recipe") == "wide-v2" and (loaded is None or ck["elapsed"] > loaded[1]["elapsed"]):
        loaded = (path, ck)
if loaded:
    path, ck = loaded
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    scaler.load_state_dict(ck["scaler"])
    step, prev_elapsed, best, history = ck["step"], ck["elapsed"], ck["best"], ck["history"]
    for name in ("best.pt", "final.pt"):
        bp = os.path.join(os.path.dirname(path), name)
        if os.path.exists(bp) and os.path.abspath(bp) != os.path.abspath(os.path.join(OUT, name)):
            torch.save(torch.load(bp, map_location="cpu"), os.path.join(OUT, name))
    print(f"resumed round 2 from {path}: step {step}, {prev_elapsed / 3600:.2f} h trained, best score {best:.3f}")
else:
    starts = [p for p in glob.glob(os.path.join(INPUT, "**", "best.pt"), recursive=True)]
    if starts:
        sd = torch.load(starts[0], map_location="cpu")
        model.load_state_dict(sd.get("model", sd))
        print("starting from the first notebook's model:", starts[0])
    else:
        print("WARNING: no best.pt found under", INPUT, "- starting from scratch")


def loss_fn(logit, y):
    """Cross-entropy plus a Tversky overlap term; MISS_WEIGHT > 0.5 makes a missed fault
    voxel cost more than a false pick."""
    bce = F.binary_cross_entropy_with_logits(logit, y)
    pr = torch.sigmoid(logit)
    tp = (pr * y).sum()
    fn = ((1 - pr) * y).sum()
    fp = (pr * (1 - y)).sum()
    return bce + 1 - (tp + 1) / (tp + MISS_WEIGHT * fn + (1 - MISS_WEIGHT) * fp + 1)


@torch.no_grad()
def predict(cubes):
    model.eval()
    out = []
    for s, _ in cubes:
        x = torch.from_numpy(s)[None, None].to(device)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
            logit = model(x)
        out.append(torch.sigmoid(logit.float())[0, 0].cpu().numpy())
    model.train()
    return out


def predict_val():
    return predict(val)


def scores():
    old = f1_table(np.concatenate([p.ravel() for p in predict(val)]), truth)
    wide = f1_table(np.concatenate([p.ravel() for p in predict(wide_val)]), wide_truth)
    return old, wide


def checkpoint(elapsed, train_loss):
    global best
    old, wide = scores()
    bo, bw = max(old, key=old.get), max(wide, key=wide.get)
    score = 0.5 * (old[0.5] + wide[0.5])
    row = dict(step=step, hours=round(elapsed / 3600, 3), train_loss=round(train_loss, 4),
               old_f1_at_0p5=round(old[0.5], 4), old_f1_best=round(old[bo], 4),
               wide_f1_at_0p5=round(wide[0.5], 4), wide_f1_best=round(wide[bw], 4), score=round(score, 4))
    history.append(row)
    print(f"== {row['hours']:.2f} h step {step}: loss {train_loss:.4f}  old F1@0.5 {old[0.5]:.3f} "
          f"(best {old[bo]:.3f} at {bo})  wide F1@0.5 {wide[0.5]:.3f} (best {wide[bw]:.3f} at {bw})  "
          f"score {score:.3f}", flush=True)
    weights = {k: v.cpu() for k, v in model.state_dict().items()}
    torch.save(weights, os.path.join(OUT, "final.pt"))
    if score > best:
        best = score
        torch.save(weights, os.path.join(OUT, "best.pt"))
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                "step": step, "elapsed": elapsed, "best": best, "history": history, "recipe": "wide-v2"},
               os.path.join(OUT, "last.pt"))
    with open(os.path.join(OUT, "history.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        w.writeheader()
        w.writerows(history)


if not history:  # where the starting model stands on both score sets, before any training
    old, wide = scores()
    print(f"== before training: old F1@0.5 {old[0.5]:.3f}  wide F1@0.5 {wide[0.5]:.3f}", flush=True)

# ---- training loop: cosine learning rate over the TOTAL_HOURS budget ----
t0, last_eval, losses = time.time(), time.time(), []
finished = prev_elapsed >= TOTAL_HOURS * 3600
while not finished:
    sess = time.time() - t0
    elapsed = prev_elapsed + sess
    frac = elapsed / (TOTAL_HOURS * 3600)
    if frac >= 1 or sess >= SESSION_HOURS * 3600:
        break
    lr = LR * min(1.0, (step + 1) / 300) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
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
print(f"session over: {total / 3600:.2f} of {TOTAL_HOURS:g} h used, best score {best:.3f}")
print("TRAINING COMPLETE" if total >= TOTAL_HOURS * 3600 * 0.999 else
      "NOT FINISHED: attach this version's output as input and run again to continue")
'''

REPORT = '''# ---- curves and a visual check on one cube from the wider generator, using the best model ----
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(14, 4))
h = [r["hours"] for r in history]
ax[0].plot(h, [r["train_loss"] for r in history])
ax[0].set_xlabel("training hours"), ax[0].set_ylabel("training loss")
ax[1].plot(h, [r["old_f1_at_0p5"] for r in history], label="old cubes, F1 at 0.5")
ax[1].plot(h, [r["wide_f1_at_0p5"] for r in history], label="wide cubes, F1 at 0.5")
ax[1].axhline(REF_BEST, color="k", ls="--", label="faultSeg reference on old cubes")
ax[1].set_xlabel("training hours"), ax[1].set_ylabel("held-out F1"), ax[1].legend()
fig.savefig(os.path.join(OUT, "curves.png"), dpi=90, bbox_inches="tight")

model.load_state_dict(torch.load(os.path.join(OUT, "best.pt"), map_location=device))
pred = predict(wide_val)
nshow = min(4, len(wide_val))
fig, ax = plt.subplots(3, nshow, figsize=(5 * nshow, 15), squeeze=False)
for c in range(nshow):
    s, f = wide_val[c]
    for a, img, title, kw in [(ax[0, c], s[:, 64], "seismic", dict(cmap="gray", vmin=-2.5, vmax=2.5)),
                              (ax[1, c], f[:, 64], "true faults", dict(cmap="gray_r", vmin=0, vmax=1)),
                              (ax[2, c], pred[c][:, 64], "this model", dict(cmap="gray_r", vmin=0, vmax=1))]:
        a.imshow(img, **kw), a.set_title(f"{title} (wide cube {c})"), a.axis("off")
fig.savefig(os.path.join(OUT, "example.png"), dpi=90, bbox_inches="tight")
print("files in", OUT, sorted(os.listdir(OUT)))
'''

code_cells = [CONFIG, v1.DATA, SYNTH_HEAD + synth, LOADER, v1.MODEL_HEAD + v1.model, TRAIN, REPORT]

nb = {"cells": [v1.cell("markdown", MD_INTRO)] + [v1.cell("code", c) for c in code_cells],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 4}
json.dump(nb, open("kaggle/faultseg_train_kaggle_v2.ipynb", "w"), indent=1)
open("kaggle/_cells2.py", "w").write("\n\n".join(code_cells))
print("wrote kaggle/faultseg_train_kaggle_v2.ipynb with", len(nb["cells"]), "cells")
