"""Build a 3D seismic + fault-label block from the CRACKS zip archives.

Output out/cracks_vol.npz, all arrays shaped (section 400, depth 255, crossline 701):
  seis    float32  amplitude recovered from the red/white/blue images (red minus blue)
  pos     uint8    1 = fault (thinned consensus of the 8 practitioners and the expert)
  weight  uint8    loss weight x10: 0 ignore, 3 unlabelled background, 10 trusted
  exp_fault / exp_nofault  uint8  the expert's own fault and "no fault" picks
  has_expert  bool per section

Label values in the archives: 0 unlabelled, 1 confident no-fault region,
2 uncertain fault, 3 confident fault.
"""
import io
import zipfile

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

NS, NZ, NX = 400, 255, 701
zi = zipfile.ZipFile("dl/cracks/images.zip")
zl = zipfile.ZipFile("dl/cracks/fault_segmentations.zip")
img_names, lab_names = set(zi.namelist()), set(zl.namelist())
WHO = [f"practitioner{i}" for i in range(1, 9)] + ["expert"]


def thin(mask):
    """Reduce steep, several-pixel-wide picks to 2 pixels: centre of each horizontal run."""
    out = np.zeros_like(mask)
    for r in range(mask.shape[0]):
        d = np.diff(np.r_[0, mask[r].astype(np.int8), 0])
        for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            c = (a + b - 1) // 2
            out[r, c:min(c + 2, mask.shape[1])] = 1
    return out


seis = np.zeros((NS, NZ, NX), np.float32)
pos = np.zeros((NS, NZ, NX), np.uint8)
weight = np.zeros((NS, NZ, NX), np.uint8)
exp_fault = np.zeros((NS, NZ, NX), np.uint8)
exp_nofault = np.zeros((NS, NZ, NX), np.uint8)
has_img = np.zeros(NS, bool)
has_expert = np.zeros(NS, bool)
n_annot = np.zeros(NS, int)
lat = np.ones((1, 5), bool)  # +-2 pixels laterally: annotators draw the same fault slightly apart

for k in range(1, NS + 1):
    s = k - 1
    name = f"images/section_{k:03d}.png"
    if name in img_names:
        a = np.array(Image.open(io.BytesIO(zi.read(name)))).astype(np.float32)
        seis[s] = a[..., 0] - a[..., 2]
        has_img[s] = True
    votes = np.zeros((NZ, NX), np.int16)
    nofault = np.zeros((NZ, NX), bool)
    for who in WHO:
        ln = f"Fault segmentations/{who}/section_{k:03d}.png"
        if ln not in lab_names:
            continue
        lab = np.array(Image.open(io.BytesIO(zl.read(ln))))
        n_annot[s] += 1
        f = lab >= 2
        votes += ndi.binary_dilation(f, lat)
        nofault |= lab == 1
        if who == "expert":
            has_expert[s] = True
            exp_fault[s] = thin(f)
            exp_nofault[s] = lab == 1
    if not has_img[s] or n_annot[s] == 0:
        continue
    agreed = votes >= 2
    if has_expert[s]:
        agreed |= ndi.binary_dilation(exp_fault[s].astype(bool), lat)
    p = thin(agreed)
    pos[s] = p
    w = np.full((NZ, NX), 3, np.uint8)                 # unlabelled background: low weight
    w[nofault & (votes == 0)] = 10                     # someone said "no fault", nobody disagreed
    w[(votes >= 1)] = 0                                # disputed or near a pick: ignore
    w[ndi.binary_dilation(p.astype(bool), np.ones((1, 7), bool))] = 0   # +-3 px tolerance band
    w[p == 1] = 10
    weight[s] = w

# fill the few missing images from their neighbours (their labels stay weight 0)
for s in np.where(~has_img)[0]:
    lo, hi = max(s - 1, 0), min(s + 1, NS - 1)
    seis[s] = 0.5 * (seis[lo] + seis[hi])
print("missing images:", (np.where(~has_img)[0] + 1).tolist())
print("annotators per section: min", n_annot.min(), "median", int(np.median(n_annot)), "max", n_annot.max())
print("expert sections:", int(has_expert.sum()))
print("fault fraction", round(float(pos.mean()), 4), "| ignored", round(float((weight == 0).mean()), 3),
      "| trusted background", round(float(((weight == 10) & (pos == 0)).mean()), 3),
      "| low-weight background", round(float((weight == 3).mean()), 3))
np.savez_compressed("out/cracks_vol.npz", seis=seis, pos=pos, weight=weight, exp_fault=exp_fault,
                    exp_nofault=exp_nofault, has_expert=has_expert, has_img=has_img)
print("saved out/cracks_vol.npz", seis.shape)
