"""Plot F3 seismic sections with the predicted fault probability overlaid.

  python plot_f3.py out/f3.npy out/f3_fault.npy out/f3 --il 250 450 --xl 700 1000 --t 1200 1600
Line numbers are real inline / crossline numbers and time in ms. If the fault
cube is a sub-volume, give its index offset with --off IL_INDEX XL_INDEX.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("seis")
p.add_argument("fault")
p.add_argument("prefix")
p.add_argument("--il", type=int, nargs="*", default=[])
p.add_argument("--xl", type=int, nargs="*", default=[])
p.add_argument("--t", type=float, nargs="*", default=[])
p.add_argument("--off", type=int, nargs=2, default=[0, 0])
p.add_argument("--thr", type=float, default=0.3)
args = p.parse_args()

ax = np.load(args.seis.replace(".npy", "_axes.npz"))
ILS, XLS, T = ax["ilines"], ax["xlines"], ax["t"]
fault = np.load(args.fault, mmap_mode="r")
o_il, o_xl = args.off
n_il, n_xl = fault.shape[:2]
seis = np.load(args.seis, mmap_mode="r")[o_il:o_il + n_il, o_xl:o_xl + n_xl]
ILS, XLS = ILS[o_il:o_il + n_il], XLS[o_xl:o_xl + n_xl]
clip = 2.5 * float(np.std(seis[::7, ::7, ::3]))


def panel(s, f, extent, xlabel, ylabel, title, name, aspect):
    fig, axs = plt.subplots(1, 2, figsize=(20, 8), sharex=True, sharey=True)
    for a in axs:
        a.imshow(s, cmap="gray", vmin=-clip, vmax=clip, extent=extent, aspect=aspect)
        a.set_xlabel(xlabel)
    im = axs[1].imshow(np.ma.masked_less(f, args.thr), cmap="autumn_r", vmin=args.thr, vmax=1,
                       extent=extent, aspect=aspect, alpha=0.85, interpolation="nearest")
    axs[0].set_ylabel(ylabel)
    axs[0].set_title(title + " - seismic")
    axs[1].set_title(title + f" - fault probability > {args.thr}")
    fig.colorbar(im, ax=axs, fraction=0.02, pad=0.01, label="fault probability")
    fig.savefig(f"{args.prefix}_{name}.png", dpi=80, bbox_inches="tight")
    plt.close(fig)
    print("wrote", f"{args.prefix}_{name}.png")


for il in args.il:
    i = int(np.searchsorted(ILS, il))
    panel(seis[i].T, fault[i].T / 255.0, [XLS[0], XLS[-1], T[-1], T[0]], "crossline", "time (ms)",
          f"F3 inline {il}", f"il{il}", "auto")
for xl in args.xl:
    i = int(np.searchsorted(XLS, xl))
    panel(seis[:, i].T, fault[:, i].T / 255.0, [ILS[0], ILS[-1], T[-1], T[0]], "inline",
          "time (ms)", f"F3 crossline {xl}", f"xl{xl}", "auto")
for t in args.t:
    i = int(np.argmin(np.abs(T - t)))
    panel(seis[:, :, i], fault[:, :, i] / 255.0, [XLS[0], XLS[-1], ILS[-1], ILS[0]], "crossline",
          "inline", f"F3 time slice {T[i]:.0f} ms", f"t{int(T[i])}", "equal")
