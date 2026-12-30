"""Loader for the synthetic validation cubes shipped with xinwucwp/faultSeg."""
import os
import numpy as np

WU_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "tp", "fs", "data", "validation")


def load_wu(k, n=128):
    """Return (seismic, fault) for validation cube k, axis order (z, y, x), z-scored."""
    s = np.fromfile(os.path.join(WU_DIR, "seis", f"{k}.dat"), dtype=np.single)
    f = np.fromfile(os.path.join(WU_DIR, "fault", f"{k}.dat"), dtype=np.single)
    s = s.reshape(n, n, n).T
    f = f.reshape(n, n, n).T
    s = (s - s.mean()) / s.std()
    return np.ascontiguousarray(s), np.ascontiguousarray(f)
