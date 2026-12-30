"""Grid the F3 SEG-Y into a regular (inline, crossline, time) cube saved as .npy.

The file has an irregular trace count, so traces are placed by their inline /
crossline headers instead of relying on segyio's geometry inference.
"""
import sys
import numpy as np
import segyio

SGY = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else "out/f3.npy"

with segyio.open(SGY, "r", ignore_geometry=True) as f:
    il = f.attributes(segyio.TraceField.INLINE_3D)[:]
    xl = f.attributes(segyio.TraceField.CROSSLINE_3D)[:]
    t = np.asarray(f.samples)
    print("traces", f.tracecount, "samples", t.size, "t", t[0], t[-1],
          "format", f.bin[segyio.BinField.Format])
    print(segyio.tools.wrap(f.text[0])[:800].encode("ascii", "replace").decode())
    ils, xls = np.unique(il), np.unique(xl)
    print("inlines", ils[0], ils[-1], ils.size, "step", np.unique(np.diff(ils)))
    print("xlines", xls[0], xls[-1], xls.size, "step", np.unique(np.diff(xls)))
    ii, xi = np.searchsorted(ils, il), np.searchsorted(xls, xl)
    pairs = ii.astype(np.int64) * xls.size + xi
    print("duplicate traces", pairs.size - np.unique(pairs).size,
          "empty grid cells", ils.size * xls.size - np.unique(pairs).size)
    cube = np.zeros((ils.size, xls.size, t.size), np.float32)
    data = f.trace.raw[:]
    cube[ii, xi] = data
np.save(OUT, cube)
np.savez(OUT.replace(".npy", "_axes.npz"), ilines=ils, xlines=xls, t=t)
print("saved", OUT, cube.shape, "std", cube.std(), "min", cube.min(), "max", cube.max())
