"""Convert faultSeg Keras .hdf5 weights to a PyTorch state dict for fseg.model.FaultUNet."""
import sys, h5py, torch, numpy as np
src, dst = sys.argv[1], sys.argv[2]
names = ["enc1.0","enc1.2","enc2.0","enc2.2","enc3.0","enc3.2","mid.0","mid.2",
         "dec3.0","dec3.2","dec2.0","dec2.2","dec1.0","dec1.2","out"]
g = h5py.File(src, "r")["model_weights"]
sd = {}
for i, n in enumerate(names, 1):
    k = np.array(g[f"conv3d_{i}/conv3d_{i}/kernel:0"]); b = np.array(g[f"conv3d_{i}/conv3d_{i}/bias:0"])
    sd[n + ".weight"] = torch.from_numpy(k).permute(4, 3, 0, 1, 2).contiguous()
    sd[n + ".bias"] = torch.from_numpy(b)
torch.save(sd, dst); print("saved", dst, sum(v.numel() for v in sd.values()), "params")
