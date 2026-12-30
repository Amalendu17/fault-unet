"""F3 sections with the Kaggle model at several thresholds, faultSeg at 0.8 for reference."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
K = np.load("out/f3_fault_ft.npy", mmap_mode="r"); W = np.load("out/f3_fault_wu_fseg70.npy", mmap_mode="r")
panels = [("Fine-tuned model > 0.5", K, .5), ("Fine-tuned model > 0.7", K, .7), ("Fine-tuned model > 0.8", K, .8), ("faultSeg (fseg-70) > 0.8", W, .8)]
ax = np.load("out/f3_axes.npz"); ILS, XLS, T = ax["ilines"], ax["xlines"], ax["t"]
seis = np.load("out/f3.npy", mmap_mode="r"); clip = 2.5 * float(np.std(seis[::7, ::7, ::3]))
def fig(get, extent, xl, yl, title, name):
    f, axs = plt.subplots(2, 2, figsize=(22, 13), sharex=True, sharey=True); s = get(seis)
    for a, (lab, vol, thr) in zip(axs.ravel(), panels):
        a.imshow(s, cmap="gray", vmin=-clip, vmax=clip, extent=extent, aspect="auto")
        b = np.asarray(get(vol), np.float32) / 255 > thr
        a.imshow(np.ma.masked_equal(b, 0), cmap="autumn", vmin=0, vmax=1, extent=extent, aspect="auto", interpolation="nearest")
        a.set_title(f"{title}: {lab}", fontsize=12); a.set_xlabel(xl); a.set_ylabel(yl)
    f.tight_layout(); f.savefig(f"out/thrft_f3_{name}.png", dpi=70); plt.close(f); print("wrote", name)
for il in (280, 450):
    i = int(np.argmin(np.abs(ILS - il)))
    fig(lambda v: v[i].T, [XLS[0], XLS[-1], T[-1], T[0]], "crossline", "time (ms)", f"Inline {il}", f"il{il}")
k = int(np.argmin(np.abs(T - 1700)))
fig(lambda v: v[:, :, k], [XLS[0], XLS[-1], ILS[-1], ILS[0]], "crossline", "inline", "Time slice 1700 ms", "t1700")
