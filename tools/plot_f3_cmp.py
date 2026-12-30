"""Side-by-side F3 sections: seismic and each model's fault picks at one threshold."""
import sys, os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
THR = 0.5
models = [("Your Kaggle model (11 h)", "out/f3_fault_kaggle11h.npy"),
          ("faultSeg (newer weights, fseg-70)", "out/f3_fault_wu_fseg70.npy"),
          ("faultSeg (original 2018 weights)", "out/f3_fault_wu_orig.npy")]
models = [(n, np.load(f, mmap_mode="r")) for n, f in models if os.path.exists(f)]
ax = np.load("out/f3_axes.npz"); ILS, XLS, T = ax["ilines"], ax["xlines"], ax["t"]
seis = np.load("out/f3.npy", mmap_mode="r")
clip = 2.5 * float(np.std(seis[::7, ::7, ::3]))
def fig(get, extent, xl, yl, title, name, aspect, horiz):
    n = len(models) + 1
    f, axs = plt.subplots(*((1, n) if horiz else ((n + 1) // 2, 2)), figsize=(22, 7.5 if horiz else 13), sharex=True, sharey=True)
    axs = np.ravel(axs); s = get(seis)
    for a, (lab, vol) in zip(axs, [("seismic", None)] + models):
        a.imshow(s, cmap="gray", vmin=-clip, vmax=clip, extent=extent, aspect=aspect)
        if vol is not None:
            p = np.asarray(get(vol), np.float32) / 255
            a.imshow(np.ma.masked_less(p, THR), cmap="autumn_r", vmin=THR, vmax=1, extent=extent, aspect=aspect, alpha=0.9, interpolation="nearest")
            lab += f" - probability > {THR}"
        a.set_title(f"{title}: {lab}", fontsize=11); a.set_xlabel(xl); a.set_ylabel(yl)
    for a in axs[n:]: a.axis("off")
    f.tight_layout(); f.savefig(f"out/cmp_f3_{name}.png", dpi=70); plt.close(f); print("wrote", name)
for il in (280, 450):
    i = int(np.argmin(np.abs(ILS - il)))
    fig(lambda v: v[i].T, [XLS[0], XLS[-1], T[-1], T[0]], "crossline", "time (ms)", f"Inline {il}", f"il{il}", "auto", False)
j = int(np.argmin(np.abs(XLS - 1000)))
fig(lambda v: v[:, j].T, [ILS[0], ILS[-1], T[-1], T[0]], "inline", "time (ms)", "Crossline 1000", "xl1000", "auto", False)
for t in (1500, 1700):
    k = int(np.argmin(np.abs(T - t)))
    fig(lambda v: v[:, :, k], [XLS[0], XLS[-1], ILS[-1], ILS[0]], "crossline", "inline", f"Time slice {t} ms", f"t{t}", "auto", True)
