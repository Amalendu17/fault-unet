"""Fault probability for a seismic cube with overlapping, blended patches.

Input cube axis order is (inline, crossline, time). Output is uint8
(0-255 = probability 0-1) with the same shape.

  python predict.py out/f3.npy out/f3_fault.npy --ckpt out/best.pt
  python predict.py out/f3.npy out/sub.npy --il 100 356 --xl 300 556   # index ranges
"""
import argparse
import time

import numpy as np
import torch

from fseg.model import load_model

p = argparse.ArgumentParser()
p.add_argument("inp")
p.add_argument("out")
p.add_argument("--ckpt", default="out/best.pt")
p.add_argument("--patch", type=int, nargs=3, default=[128, 160, 160], help="t, il, xl")
p.add_argument("--overlap", type=int, default=32)
p.add_argument("--il", type=int, nargs=2)
p.add_argument("--xl", type=int, nargs=2)
p.add_argument("--threads", type=int, default=10)
args = p.parse_args()

torch.set_num_threads(args.threads)
model = load_model(args.ckpt)

cube = np.load(args.inp, mmap_mode="r")
i0, i1 = args.il or (0, cube.shape[0])
x0, x1 = args.xl or (0, cube.shape[1])
vol = np.ascontiguousarray(np.transpose(cube[i0:i1, x0:x1], (2, 0, 1)), np.float32)  # t, il, xl
dead = np.all(vol == 0, axis=0)  # traces with no data
shape = vol.shape
patch = [min(pp, (s // 8) * 8) for pp, s in zip(args.patch, shape)]


def starts(n, pz, ov):
    if n <= pz:
        return [0]
    s = list(range(0, n - pz, pz - ov))
    return s + [n - pz]


def taper(pz, ov):
    w = np.ones(pz, np.float32)
    ramp = np.sin(np.linspace(0, np.pi / 2, ov + 2)[1:-1]) ** 2
    w[:ov], w[-ov:] = ramp, ramp[::-1]
    return w


wt = [taper(pz, min(args.overlap, pz // 4)) for pz in patch]
w3 = wt[0][:, None, None] * wt[1][None, :, None] * wt[2][None, None, :]
acc = np.zeros(shape, np.float32)
wsum = np.zeros(shape, np.float32)
grid = [(a, b, c) for a in starts(shape[0], patch[0], args.overlap)
        for b in starts(shape[1], patch[1], args.overlap)
        for c in starts(shape[2], patch[2], args.overlap)]
print("volume (t, il, xl)", shape, "patch", patch, "patches", len(grid), flush=True)
t0 = time.time()
with torch.no_grad():
    for k, (a, b, c) in enumerate(grid):
        sl = (slice(a, a + patch[0]), slice(b, b + patch[1]), slice(c, c + patch[2]))
        x = vol[sl]
        sd = x.std()
        if sd > 0:
            x = np.clip((x - x.mean()) / sd, -5, 5)
            pr = torch.sigmoid(model(torch.from_numpy(x)[None, None]))[0, 0].numpy()
            acc[sl] += pr * w3
        wsum[sl] += w3
        if (k + 1) % 10 == 0 or k + 1 == len(grid):
            el = time.time() - t0
            print(f"{k + 1}/{len(grid)} patches, {el / 60:.1f} min, "
                  f"eta {el / (k + 1) * (len(grid) - k - 1) / 60:.1f} min", flush=True)
prob = acc / np.maximum(wsum, 1e-6)
prob[:, dead] = 0
out = np.transpose((prob * 255).round().astype(np.uint8), (1, 2, 0))  # il, xl, t
np.save(args.out, out)
print("saved", args.out, out.shape, "mean prob", prob.mean(), "frac > 0.5", (prob > 0.5).mean())
