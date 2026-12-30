"""Fine-tune the fault U-Net on the CRACKS block (real F3 seismic, human fault labels).

Sections 201-264 are held out for scoring and never trained on; a 10-section gap on
each side keeps near-identical neighbouring sections out of training too.

  python finetune.py --ckpt weights/synthetic_v1_11h.pt --eval-only
  python finetune.py --ckpt weights/synthetic_v1_11h.pt --steps 1200
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

from fseg.model import load_model
from fseg.synth import augment, make_cube

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--steps", type=int, default=1200)
p.add_argument("--size", type=int, default=96)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--real-mix", type=float, default=0.6, help="share of steps on CRACKS crops")
p.add_argument("--eval-every", type=int, default=150)
p.add_argument("--threads", type=int, default=10)
p.add_argument("--tag", default="ft")
p.add_argument("--eval-only", action="store_true")
p.add_argument("--start-step", type=int, default=0, help="resume: pass the saved _last.pt as --ckpt and the step it was saved at")
p.add_argument("--random-crop", type=float, default=0.2,
               help="share of real crops taken anywhere, not only where faults were drawn")
p.add_argument("--nofault-boost", type=float, default=1.0,
               help="extra loss weight where people marked 'no fault' (x2 again where the expert did)")
args = p.parse_args()
torch.set_num_threads(args.threads)
rng = np.random.default_rng(0)

d = np.load("out/cracks_vol.npz")
# model axis order: (depth, section, crossline)
seis = np.ascontiguousarray(d["seis"].transpose(1, 0, 2))
pos = np.ascontiguousarray(d["pos"].transpose(1, 0, 2))
wgt = np.ascontiguousarray(d["weight"].transpose(1, 0, 2)).astype(np.float32) / 10.0
exp_f = np.ascontiguousarray(d["exp_fault"].transpose(1, 0, 2)).astype(bool)
exp_n = np.ascontiguousarray(d["exp_nofault"].transpose(1, 0, 2)).astype(bool)
NZ, NS, NX = seis.shape
VAL = (200, 264)
TRAIN = [(0, 190), (274, NS)]
if args.nofault_boost != 1.0:
    wgt[(wgt >= 0.99) & ~pos.astype(bool)] *= args.nofault_boost
    wgt[exp_n & ~pos.astype(bool)] *= 2.0
print("block (depth, section, crossline)", seis.shape, "val sections", VAL[0] + 1, "-", VAL[1],
      "expert sections in val:", int(d["has_expert"][VAL[0]:VAL[1]].sum()), flush=True)

model = load_model(args.ckpt)


def zs(x):
    return (x - x.mean()) / (x.std() + 1e-6)


@torch.no_grad()
def predict_slab(s0, s1):
    """Fault probability for sections s0:s1, full depth and crossline, tiled along crossline."""
    model.eval()
    x = np.pad(seis[:, s0:s1], ((0, 1), (0, 0), (0, 0)), mode="edge")      # depth 255 -> 256
    acc = np.zeros(x.shape, np.float32)
    cnt = np.zeros(x.shape, np.float32)
    w = np.ones(256, np.float32)
    w[:32] = np.linspace(0.05, 1, 32)
    w[-32:] = w[:32][::-1]
    for c in (0, 222, NX - 256):
        t = zs(x[:, :, c:c + 256])
        pr = torch.sigmoid(model(torch.from_numpy(np.ascontiguousarray(t))[None, None]))[0, 0].numpy()
        acc[:, :, c:c + 256] += pr * w
        cnt[:, :, c:c + 256] += w
    model.train()
    return (acc / cnt)[:NZ]


def evaluate(tag):
    pr = predict_slab(*VAL)
    sl = (slice(None), slice(*VAL), slice(None))
    y, w = pos[sl].astype(bool), wgt[sl]
    use = w > 0
    out = {}
    for t in (0.3, 0.5):
        b = pr > t
        tp = float((b & y & use).sum())
        fp = float((b & ~y & use).sum())
        fn = float((~b & y & use).sum())
        out[t] = (tp / max(tp + fp, 1), tp / max(tp + fn, 1), 2 * tp / max(2 * tp + fp + fn, 1))
    # expert-only checks, with a +-2 pixel lateral tolerance on position
    near = ndi.binary_dilation(pr > 0.5, np.ones((1, 1, 5), bool))
    ef, en = exp_f[sl], exp_n[sl]
    recall_e = float((near & ef).sum()) / max(float(ef.sum()), 1)
    false_e = float(((pr > 0.5) & en).sum()) / max(float(en.sum()), 1)
    print(f"== {tag}: consensus F1@0.5 {out[0.5][2]:.3f} (precision {out[0.5][0]:.3f} recall {out[0.5][1]:.3f})"
          f" | F1@0.3 {out[0.3][2]:.3f} | expert faults found {recall_e:.3f}"
          f" | flagged inside expert no-fault areas {false_e:.4f}", flush=True)
    return out[0.5][2], recall_e, false_e, pr


if args.eval_only:
    f1, re_, fe, pr = evaluate("model as given")
    np.save(f"out/{args.tag}_val_pred_before.npy", (pr * 255).astype(np.uint8))
    raise SystemExit

opt = torch.optim.Adam(model.parameters(), args.lr)
n = args.size


def real_crop():
    for _ in range(50):
        a, b = TRAIN[rng.integers(len(TRAIN))]
        s0 = int(rng.integers(a, b - n + 1))
        z0 = int(rng.integers(0, NZ - n + 1))
        x0 = int(rng.integers(0, NX - n + 1))
        sl = (slice(z0, z0 + n), slice(s0, s0 + n), slice(x0, x0 + n))
        if pos[sl].sum() > 200 or rng.random() < args.random_crop:      # mostly crops that contain faults
            break
    s, y, w = zs(seis[sl]), pos[sl].astype(np.float32), wgt[sl]
    k = int(rng.integers(0, 4))
    s, y, w = (np.rot90(v, k, (1, 2)) for v in (s, y, w))
    if rng.random() < 0.5:
        s, y, w = (v[:, ::-1] for v in (s, y, w))
    if rng.random() < 0.5:
        s = -s
    return tuple(np.ascontiguousarray(v) for v in (s, y, w))


def loss_fn(logit, y, w):
    bce = (F.binary_cross_entropy_with_logits(logit, y, reduction="none") * w).sum() / (w.sum() + 1)
    pr = torch.sigmoid(logit) * (w > 0)
    dice = 1 - (2 * (pr * y).sum() + 1) / (pr.sum() + y.sum() + 1)
    return bce + dice


log = open(f"out/{args.tag}_log.csv", "a" if args.start_step else "w")
if not args.start_step:
    log.write("step,train_loss,val_f1,expert_recall,expert_false,minutes\n")
best, t0, run = -1.0, time.time(), []
f1, re_, fe, _ = evaluate("before fine-tuning")
log.write(f"0,,{f1:.4f},{re_:.4f},{fe:.5f},0\n")
for step in range(args.start_step + 1, args.steps + 1):
    lr = args.lr * min(1.0, step / 50) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / args.steps)))
    for g in opt.param_groups:
        g["lr"] = lr
    if rng.random() < args.real_mix:
        s, y, w = real_crop()
    else:
        s, y = augment(*make_cube(n, rng), rng)
        w = np.ones_like(y)
    x, yt, wt = (torch.from_numpy(v)[None, None] for v in (s, y, w))
    opt.zero_grad()
    loss = loss_fn(model(x), yt, wt)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    opt.step()
    run.append(loss.item())
    if step % 25 == 0:
        print(f"step {step} loss {np.mean(run[-25:]):.4f} lr {lr:.2e} "
              f"{(time.time() - t0) / (step - args.start_step):.2f}s/step", flush=True)
    if step % args.eval_every == 0 or step == args.steps:
        f1, re_, fe, _ = evaluate(f"step {step}")
        log.write(f"{step},{np.mean(run[-args.eval_every:]):.4f},{f1:.4f},{re_:.4f},{fe:.5f},"
                  f"{(time.time() - t0) / 60:.1f}\n")
        log.flush()
        torch.save(model.state_dict(), f"out/{args.tag}_last.pt")
        if f1 > best:
            best = f1
            torch.save(model.state_dict(), f"out/{args.tag}_best.pt")
print("done, best held-out consensus F1", round(best, 3), flush=True)
