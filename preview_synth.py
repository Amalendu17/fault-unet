"""Compare my synthetic cubes with the faultSeg validation cubes."""
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fseg.synth import make_cube
from fseg.data import load_wu

rng = np.random.default_rng(7)
t = time.time()
mine = [make_cube(96, rng) for _ in range(4)]
print("sec per cube", (time.time() - t) / 4, "fault fraction",
      [round(float(m[1].mean()), 4) for m in mine])
wu = [load_wu(k) for k in (2, 7)]
print("wu fault fraction", [round(float(w[1].mean()), 4) for w in wu])

fig, axs = plt.subplots(2, 6, figsize=(24, 8))
for j, (s, f) in enumerate(mine + wu):
    name = f"mine {j}" if j < 4 else f"faultSeg validation {j - 4}"
    for i, (sl, kind) in enumerate([(s[:, s.shape[1] // 2], "vertical"), (s[s.shape[0] // 2], "time slice")]):
        fl = f[:, f.shape[1] // 2] if i == 0 else f[f.shape[0] // 2]
        axs[i, j].imshow(sl, cmap="gray", vmin=-2.5, vmax=2.5)
        axs[i, j].imshow(np.ma.masked_less(fl, 0.5), cmap="autumn", alpha=0.8, vmin=0, vmax=1)
        axs[i, j].set_title(f"{name} - {kind}")
        axs[i, j].axis("off")
plt.tight_layout()
plt.savefig("out/synth_preview.png", dpi=70)
