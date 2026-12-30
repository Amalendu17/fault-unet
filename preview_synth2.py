"""Preview and time the wider generator."""
import time, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from fseg.synth2 import make_cube
from fseg.synth import make_cube as make_old
rng = np.random.default_rng(11)
t = time.time(); cubes = [make_cube(128, rng) for _ in range(12)]; t2 = (time.time() - t) / 12
t = time.time(); [make_old(128, rng) for _ in range(4)]; t1 = (time.time() - t) / 4
ff = [float(c[1].mean()) for c in cubes]
print("sec per 128 cube: new %.2f old %.2f" % (t2, t1), "| fault fraction mean %.4f" % np.mean(ff), [round(v, 3) for v in ff])
print("finite", all(np.isfinite(c[0]).all() for c in cubes), "std", [round(float(c[0].std()), 2) for c in cubes][:4])
fig, axs = plt.subplots(4, 6, figsize=(24, 16))
for j, (s, f) in enumerate(cubes):
    r, c = 2 * (j // 6), j % 6
    for i, (sl, fl, kind) in enumerate([(s[:, 64], f[:, 64], "vertical"), (s[64], f[64], "time slice")]):
        a = axs[r + i, c]; a.imshow(sl, cmap="gray", vmin=-2.5, vmax=2.5)
        a.imshow(np.ma.masked_less(fl, 0.5), cmap="autumn", alpha=0.8, vmin=0, vmax=1)
        a.set_title(f"cube {j} - {kind}"); a.axis("off")
plt.tight_layout(); plt.savefig("out/synth2_preview.png", dpi=60)
