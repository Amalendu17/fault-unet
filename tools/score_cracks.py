"""Score any model on the held-out CRACKS slab (sections 201-264), same tiling as finetune.py.
Reports both seismic polarities and several thresholds."""
import sys, numpy as np, torch
from scipy import ndimage as ndi
sys.path.insert(0, ".")
from fseg.model import load_model
torch.set_num_threads(5)
d = np.load("out/cracks_vol.npz")
T = lambda k: np.ascontiguousarray(d[k].transpose(1, 0, 2))
seis, pos, wgt = T("seis"), T("pos").astype(bool), T("weight")
exp_f, exp_n = T("exp_fault").astype(bool), T("exp_nofault").astype(bool)
NZ, NS, NX = seis.shape
VAL = (200, 264)
sl = (slice(None), slice(*VAL), slice(None))
y, use, ef, en = pos[sl], wgt[sl] > 0, exp_f[sl], exp_n[sl]
K = np.ones((1, 1, 7), bool)          # +-3 px lateral tolerance
ynear = ndi.binary_dilation(y, K)

@torch.no_grad()
def predict(model, sign):
    x = sign * np.pad(seis[:, VAL[0]:VAL[1]], ((0, 1), (0, 0), (0, 0)), mode="edge")
    acc = np.zeros(x.shape, np.float32); cnt = np.zeros(x.shape, np.float32)
    w = np.ones(256, np.float32); w[:32] = np.linspace(0.05, 1, 32); w[-32:] = w[:32][::-1]
    for c in (0, 222, NX - 256):
        t = x[:, :, c:c + 256]; t = (t - t.mean()) / (t.std() + 1e-6)
        pr = torch.sigmoid(model(torch.from_numpy(np.ascontiguousarray(t))[None, None]))[0, 0].numpy()
        acc[:, :, c:c + 256] += pr * w; cnt[:, :, c:c + 256] += w
    return (acc / cnt)[:NZ]

for path in sys.argv[1:]:
    model = load_model(path)
    for sign in (1, -1):
        pr = predict(model, sign)
        np.save("out/cracks_val_" + path.replace("/", "_").replace(".pt", "") + ("_pos" if sign > 0 else "_neg") + ".npy", (pr * 255).astype(np.uint8))
        for t in (0.3, 0.5, 0.7, 0.9):
            b = pr > t
            tp = float((b & y & use).sum()); fp = float((b & ~y & use).sum()); fn = float((~b & y & use).sum())
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            bnear = ndi.binary_dilation(b, K)
            pt = float((b & ynear & use).sum()) / max(float((b & use).sum()), 1)
            rt = float((bnear & y & use).sum()) / max(float((y & use).sum()), 1)
            ft = 2 * pt * rt / max(pt + rt, 1e-9)
            print(f"{path} pol {sign:+d} thr {t}: strict F1 {f1:.3f} | +-3px F1 {ft:.3f} (P {pt:.3f} R {rt:.3f})"
                  f" | expert faults found {float((bnear & ef).sum()) / max(float(ef.sum()), 1):.3f}"
                  f" | flagged in expert no-fault {float((b & en).sum()) / max(float(en.sum()), 1):.4f}"
                  f" | flagged frac {b.mean():.4f}", flush=True)
