"""Train the fault U-Net on CPU with on-the-fly synthetic cubes.

Validation uses the faultSeg synthetic validation cubes, which this model
never trains on and which come from a different generator.

  python train.py --steps 2000            # start
  python train.py --steps 2000 --resume   # continue from out/last.pt
"""
import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from fseg.data import load_wu
from fseg.model import FaultUNet
from fseg.synth import augment, make_cube

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=2000)
p.add_argument("--size", type=int, default=96)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--eval-every", type=int, default=200)
p.add_argument("--val-cubes", type=int, default=6)
p.add_argument("--threads", type=int, default=10)
p.add_argument("--resume", action="store_true")
p.add_argument("--norm", action="store_true", help="GroupNorm after each conv")
p.add_argument("--wu-mix", type=float, default=0.0,
               help="fraction of steps that use a crop of a faultSeg cube NOT used for validation")
p.add_argument("--tag", default="", help="suffix for checkpoint and log names")
args = p.parse_args()

torch.set_num_threads(args.threads)
torch.manual_seed(0)
rng = np.random.default_rng(0)
os.makedirs("out", exist_ok=True)

model = FaultUNet(norm=args.norm)
T = args.tag
opt = torch.optim.Adam(model.parameters(), args.lr)
start, best = 0, -1.0
if args.resume and os.path.exists(f"out/last{T}.pt"):
    ck = torch.load(f"out/last{T}.pt")
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    start, best = ck["step"], ck["best"]
    rng = np.random.default_rng(start)
    print("resumed at step", start, flush=True)

val = [load_wu(k) for k in range(args.val_cubes)]
# faultSeg cubes kept out of validation, optionally mixed into training
extra = [load_wu(k) for k in range(args.val_cubes, 20)] if args.wu_mix > 0 else []


def sample():
    if extra and rng.random() < args.wu_mix:
        s, f = extra[rng.integers(len(extra))]
        o = rng.integers(0, s.shape[0] - args.size + 1, 3)
        sl = tuple(slice(a, a + args.size) for a in o)
        s, f = s[sl], f[sl]
        s = (s - s.mean()) / (s.std() + 1e-6)
    else:
        s, f = make_cube(args.size, rng)
    return augment(s, f, rng)


def loss_fn(logit, y):
    bce = F.binary_cross_entropy_with_logits(logit, y)
    pr = torch.sigmoid(logit)
    dice = 1 - (2 * (pr * y).sum() + 1) / (pr.sum() + y.sum() + 1)
    return bce + dice


@torch.no_grad()
def evaluate():
    model.eval()
    tp = fp = fn = 0.0
    bce = 0.0
    probs, truth = [], []
    for s, f in val:
        logit = model(torch.from_numpy(s)[None, None])
        y = torch.from_numpy(f)[None, None]
        bce += F.binary_cross_entropy_with_logits(logit, y).item()
        probs.append(torch.sigmoid(logit).flatten())
        truth.append(y.flatten() > 0.5)
        pred = logit > 0
        yb = y > 0.5
        tp += (pred & yb).sum().item()
        fp += (pred & ~yb).sum().item()
        fn += (~pred & yb).sum().item()
    model.train()
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    pa, ta = torch.cat(probs), torch.cat(truth)
    bf, bt = 0.0, 0.5
    for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        b = pa > t
        tpt = (b & ta).sum().item()
        f1t = 2 * tpt / max(b.sum().item() + ta.sum().item(), 1)
        if f1t > bf:
            bf, bt = f1t, t
    print(f"   best-threshold f1 {bf:.3f} at {bt}", flush=True)
    return bce / len(val), prec, rec, 2 * prec * rec / max(prec + rec, 1e-9)


log = open(f"out/train_log{T}.csv", "a")
if start == 0:
    log.write("step,train_loss,val_bce,val_precision,val_recall,val_f1,minutes\n")
t0, run = time.time(), []
for step in range(start + 1, args.steps + 1):
    lr = args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
    for g in opt.param_groups:
        g["lr"] = lr
    s, f = sample()
    x, y = torch.from_numpy(s)[None, None], torch.from_numpy(f)[None, None]
    opt.zero_grad()
    loss = loss_fn(model(x), y)
    loss.backward()
    opt.step()
    run.append(loss.item())
    if step % 20 == 0:
        print(f"step {step} loss {np.mean(run[-20:]):.4f} lr {lr:.2e} "
              f"{(time.time() - t0) / (step - start):.2f}s/step", flush=True)
    if step % args.eval_every == 0 or step == args.steps:
        vb, pr, rc, f1 = evaluate()
        print(f"== val step {step}: bce {vb:.4f} precision {pr:.3f} recall {rc:.3f} f1 {f1:.3f}",
              flush=True)
        log.write(f"{step},{np.mean(run[-args.eval_every:]):.4f},{vb:.4f},{pr:.4f},{rc:.4f},"
                  f"{f1:.4f},{(time.time() - t0) / 60:.1f}\n")
        log.flush()
        if f1 > best:
            best = f1
            torch.save(model.state_dict(), f"out/best{T}.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                    "best": best}, f"out/last{T}.pt")
print("done, best val f1", best, flush=True)
