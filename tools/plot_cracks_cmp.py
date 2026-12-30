import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = np.load("out/cracks_vol.npz")
he = np.where(d["has_expert"][200:264])[0]; k = he[len(he)//2]; s = 200 + k
seis = d["seis"][s]; ef = d["exp_fault"][s].astype(bool); pos = d["pos"][s].astype(bool)
models = [("faultSeg (newer, fseg-70)", "out/cracks_val_out_wu_fseg-70_pos.npy"),
          ("faultSeg (original 2018)", "out/cracks_val_out_wu_pretrained_model_pos.npy"),
          ("Your Kaggle model (11 h)", "out/cracks_val_out_kaggle_best_kaggle_11h_pos.npy"),
          ("Kaggle model fine-tuned on CRACKS (step 450)", "out/cracks_val_out_ft_best_pos.npy")]
fig, axs = plt.subplots(3, 2, figsize=(17, 11)); axs = axs.ravel()
v = np.percentile(np.abs(seis), 98)
def base(ax, title):
    ax.imshow(seis, cmap="gray", vmin=-v, vmax=v, aspect="auto"); ax.set_title(title, fontsize=11); ax.set_xlabel("crossline px"); ax.set_ylabel("depth px")
base(axs[0], f"CRACKS held-out section {s+1}: seismic")
base(axs[1], "Human labels: expert (red), practitioner consensus (yellow)")
axs[1].imshow(np.ma.masked_equal(pos, 0), cmap="Wistia", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
axs[1].imshow(np.ma.masked_equal(ef, 0), cmap="autumn", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
for ax, (name, f) in zip(axs[2:], models):
    p = np.load(f)[:, k, :] / 255.0
    base(ax, name + " - probability > 0.5")
    ax.imshow(np.ma.masked_less(p, 0.5), cmap="autumn_r", vmin=0.5, vmax=1, aspect="auto", interpolation="nearest")
fig.tight_layout(); fig.savefig("out/cmp_cracks_section.png", dpi=80); print("section", s+1)
