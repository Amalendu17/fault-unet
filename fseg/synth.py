"""Synthetic faulted seismic cubes with exact fault labels.

Follows the recipe of Wu et al. (2019): a layered reflectivity model is
folded, cut by planar faults with spatially varying slip, convolved with a
Ricker wavelet and contaminated with band-limited noise.

Everything is done as a backward coordinate mapping, so no 3D resampling is
needed: each output voxel is traced back through the faults (youngest first)
and the folding to a depth in a 1D layered impedance log.

Axis order of the returned arrays is (z, y, x) with z vertical.
"""
import numpy as np
from scipy import ndimage as ndi

FINE = 4  # oversampling of the 1D impedance log


def _impedance_log(rng, length):
    """Piecewise-constant impedance with random layer thicknesses."""
    out = np.empty(length * FINE, np.float32)
    i = 0
    tmax = rng.uniform(3, 9)
    while i < out.size:
        t = int(rng.uniform(1.0, tmax) * FINE)
        out[i:i + t] = rng.normal()
        i += t
    return ndi.gaussian_filter1d(out, 0.4 * FINE)


def _ricker(fpeak):
    half = int(np.ceil(1.5 / fpeak))
    t = np.arange(-half, half + 1, dtype=np.float32)
    a = (np.pi * fpeak * t) ** 2
    return ((1 - 2 * a) * np.exp(-a)).astype(np.float32)


def make_cube(n=96, rng=None, max_faults=4):
    """Return (seismic, fault_label), both float32 with shape (n, n, n)."""
    rng = np.random.default_rng() if rng is None else rng
    ax = np.arange(n, dtype=np.float32)
    z, y, x = np.meshgrid(ax, ax, ax, indexing="ij")
    label = np.zeros((n, n, n), bool)

    # ---- faults: undo them youngest-first on the coordinate fields ----
    nfault = 0 if rng.random() < 0.1 else rng.integers(1, max_faults + 1)  # some unfaulted cubes
    for _ in range(nfault):
        strike = rng.uniform(0, 2 * np.pi)
        dip = np.deg2rad(rng.uniform(45, 85))
        hy, hx = np.sin(strike), np.cos(strike)
        nz, ny, nx = np.cos(dip), np.sin(dip) * hy, np.sin(dip) * hx  # plane normal
        dz, dy, dx = np.sin(dip), -np.cos(dip) * hy, -np.cos(dip) * hx  # down-dip
        z0, y0, x0 = rng.uniform(0.1 * n, 0.9 * n, 3)
        rz, ry, rx = z - z0, y - y0, x - x0
        dist = rz * nz + ry * ny + rx * nx
        smax = rng.uniform(2.0, 0.18 * n) * rng.choice([-1.0, 1.0])
        sig = rng.uniform(0.35, 1.0) * n
        slip = smax * np.exp(-(rz * rz + ry * ry + rx * rx) / (2 * sig * sig))
        label |= (np.abs(dist) < 0.8) & (np.abs(slip) > 1.0)
        hang = dist > 0
        z = np.where(hang, z - slip * dz, z)
        y = np.where(hang, y - slip * dy, y)
        x = np.where(hang, x - slip * dx, x)

    # ---- folding: vertical shift = Gaussian bumps growing with depth + planar dip ----
    shift = np.full_like(z, rng.uniform(-5, 5))
    bumps = np.zeros_like(z)
    for _ in range(rng.integers(1, 6)):
        cy, cx = rng.uniform(-0.2 * n, 1.2 * n, 2)
        s = rng.uniform(0.15, 0.45) * n
        bumps += rng.uniform(-0.12, 0.12) * n * np.exp(
            -((y - cy) ** 2 + (x - cx) ** 2) / (2 * s * s))
    shift += bumps * (rng.uniform(0.2, 1.0) + rng.uniform(0.0, 1.2) * z / n)
    smax_dip = 1.0 if rng.random() < 0.3 else 0.3  # occasionally steep regional dip
    az = rng.uniform(0, 2 * np.pi)
    slope = rng.uniform(0, smax_dip)
    shift += slope * (np.sin(az) * (y - n / 2) + np.cos(az) * (x - n / 2))
    zsrc = z + shift

    # ---- layered impedance sampled at the traced-back depth ----
    pad = 2 * n  # generous margin above and below
    log = _impedance_log(rng, n + 2 * pad)
    pos = np.clip((zsrc + pad) * FINE, 0, log.size - 2)
    i0 = pos.astype(np.int32)
    w = pos - i0
    imp = log[i0] * (1 - w) + log[i0 + 1] * w

    # ---- reflectivity, wavelet, lateral amplitude variation, noise ----
    refl = np.gradient(imp, axis=0)
    seis = ndi.convolve1d(refl, _ricker(rng.uniform(0.08, 0.22)), axis=0, mode="nearest")
    lat = rng.uniform(0.0, 0.9)
    if lat > 0.2:
        seis = ndi.gaussian_filter(seis, (0, lat, lat))
    amp = ndi.zoom(rng.uniform(0.5, 1.5, (4, 4, 4)).astype(np.float32), n / 4, order=1)
    seis = seis * amp[:n, :n, :n]
    noise = ndi.gaussian_filter(rng.normal(size=seis.shape).astype(np.float32),
                                rng.uniform(0.5, 1.5))
    level = rng.uniform(0.6, 1.5) if rng.random() < 0.15 else rng.uniform(0.0, 0.6) ** 1.5
    seis = seis + noise * (level * seis.std() / (noise.std() + 1e-6))
    seis = (seis - seis.mean()) / (seis.std() + 1e-6)
    return seis.astype(np.float32), label.astype(np.float32)


def augment(seis, label, rng):
    """Random rotation about the vertical axis, horizontal flips, polarity flip."""
    k = int(rng.integers(0, 4))
    seis, label = np.rot90(seis, k, (1, 2)), np.rot90(label, k, (1, 2))
    if rng.random() < 0.5:
        seis, label = seis[:, ::-1], label[:, ::-1]
    if rng.random() < 0.5:
        seis = -seis
    return np.ascontiguousarray(seis), np.ascontiguousarray(label)
