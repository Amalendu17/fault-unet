"""Wider synthetic faulted-seismic generator (version 2).

Same backward-mapping idea as synth.py, with more of what real volumes show:
large-throw faults that cut the whole cube, curved (listric) faults, sets of
parallel and conjugate faults, faults that die out upward, an unfaulted younger
sequence above an unconformity, chaotic intervals with no faults, bright and
transparent packages, wavelets that change with depth and are not zero phase,
per-trace gain stripes and dead-trace areas.

Axis order of the returned arrays is (z, y, x) with z vertical.
"""
import numpy as np
from scipy import ndimage as ndi

FINE = 4  # oversampling of the 1D impedance log


def _smooth_field(rng, n, cell):
    """Cheap smooth random 3D field (unit-ish variance): coarse noise, linearly upsampled."""
    m = max(int(np.ceil(n / cell)) + 1, 2)
    f = ndi.zoom(rng.normal(size=(m, m, m)).astype(np.float32), n / (m - 1), order=1)
    return f[:n, :n, :n]


def _impedance_log(rng, length):
    """Piecewise-constant impedance; layer thickness and contrast vary in packages."""
    out = np.empty(length * FINE, np.float32)
    i = 0
    tmax = rng.uniform(3, 10)
    while i < out.size:
        t = int(rng.uniform(1.0, tmax) * FINE)
        out[i:i + t] = rng.normal()
        i += t
        if rng.random() < 0.03:  # new package: different bedding thickness
            tmax = rng.uniform(3, 10)
    if rng.random() < 0.5:  # bright and near-transparent packages
        k = max(out.size // (40 * FINE), 4)
        env = np.interp(np.linspace(0, k - 1, out.size), np.arange(k),
                        rng.choice([0.25, 0.5, 0.8, 1.0, 1.0, 1.5], k))
        out *= env.astype(np.float32)
    return ndi.gaussian_filter1d(out, 0.4 * FINE)


def _wavelet(rng, fpeak):
    """Ricker wavelet with a random constant phase rotation (real data is rarely zero phase)."""
    half = int(np.ceil(1.5 / fpeak))
    t = np.arange(-half, half + 1, dtype=np.float32)
    a = (np.pi * fpeak * t) ** 2
    w = (1 - 2 * a) * np.exp(-a)
    phi = np.deg2rad(rng.choice([0.0, rng.uniform(-90, 90)]))
    if phi != 0.0:
        spec = np.fft.fft(w)
        spec *= np.exp(-1j * phi * np.sign(np.fft.fftfreq(w.size)))
        w = np.real(np.fft.ifft(spec))
    return w.astype(np.float32)


def _fault_plan(rng, n):
    """List of fault parameter dicts, youngest first."""
    r = rng.random()
    if r < 0.08:
        return []
    faults = []

    def one(strike, dip, centre, smax, through):
        faults.append(dict(strike=strike, dip=dip, c=centre, smax=smax,
                           sig=(rng.uniform(1.5, 4.0) if through else rng.uniform(0.3, 1.0)) * n,
                           curve=rng.uniform(-1, 1) * 0.004 * (128 / n) if rng.random() < 0.4 else 0.0,
                           bend=rng.uniform(-1, 1) * 0.003 * (128 / n) if rng.random() < 0.3 else 0.0,
                           top=rng.uniform(0.1, 0.6) * n if rng.random() < 0.25 else None))

    def sign():
        return rng.choice([-1.0, 1.0])

    if r < 0.55:  # independent faults
        for _ in range(int(rng.integers(1, 6))):
            big = rng.random() < 0.3
            smax = (rng.uniform(0.15, 0.35) if big else rng.uniform(0.015, 0.18)) * n * sign()
            one(rng.uniform(0, 2 * np.pi), np.deg2rad(rng.uniform(35, 88)),
                rng.uniform(0.1 * n, 0.9 * n, 3), smax, big or rng.random() < 0.3)
    else:  # a set of sub-parallel faults (domino, horst-and-graben or conjugate), plus maybe a big one
        strike = rng.uniform(0, 2 * np.pi)
        dip = np.deg2rad(rng.uniform(50, 85))
        style = rng.choice(["domino", "graben", "conjugate"])
        k = int(rng.integers(3, 8))
        gap = rng.uniform(0.08, 0.22) * n
        start = rng.uniform(0.0, 0.3) * n
        s0 = sign()
        for i in range(k):
            off = start + i * gap + rng.uniform(-0.25, 0.25) * gap
            centre = np.array([rng.uniform(0.2, 0.8) * n,
                               n / 2 + (off - 0.5 * n) * np.sin(strike) + rng.uniform(-0.2, 0.2) * n * np.cos(strike),
                               n / 2 + (off - 0.5 * n) * np.cos(strike) - rng.uniform(-0.2, 0.2) * n * np.sin(strike)])
            st = strike + np.deg2rad(rng.uniform(-10, 10))
            dp = dip + np.deg2rad(rng.uniform(-6, 6))
            if style == "conjugate" and i % 2:
                st += np.pi
            sg = s0 if style != "graben" else s0 * (1 if i % 2 else -1)
            one(st, dp, centre, rng.uniform(0.012, 0.09) * n * sg, rng.random() < 0.5)
        if rng.random() < 0.35:
            one(rng.uniform(0, 2 * np.pi), np.deg2rad(rng.uniform(40, 80)), rng.uniform(0.2 * n, 0.8 * n, 3),
                rng.uniform(0.15, 0.35) * n * sign(), True)
        order = rng.permutation(len(faults))
        faults = [faults[i] for i in order]
    return faults


def make_cube(n=96, rng=None, max_faults=None):
    """Return (seismic, fault_label), both float32 with shape (n, n, n)."""
    rng = np.random.default_rng() if rng is None else rng
    ax = np.arange(n, dtype=np.float32)
    z, y, x = np.meshgrid(ax, ax, ax, indexing="ij")
    z_out = z
    label = np.zeros((n, n, n), bool)

    # ---- faults: undo them youngest-first on the coordinate fields ----
    for f in _fault_plan(rng, n):
        hy, hx = np.sin(f["strike"]), np.cos(f["strike"])
        cd, sd = np.cos(f["dip"]), np.sin(f["dip"])
        nz, ny, nx = cd, sd * hy, sd * hx          # plane normal
        dz, dy, dx = sd, -cd * hy, -cd * hx        # down-dip
        rz, ry, rx = z - f["c"][0], y - f["c"][1], x - f["c"][2]
        dist = rz * nz + ry * ny + rx * nx
        if f["curve"]:                              # listric: the plane bends with distance down dip
            dist = dist + f["curve"] * (rz * dz + ry * dy + rx * dx) ** 2
        if f["bend"]:                               # curved in map view
            dist = dist + f["bend"] * (ry * hx - rx * hy) ** 2
        slip = f["smax"] * np.exp(-(rz * rz + ry * ry + rx * rx) / (2 * f["sig"] ** 2))
        if f["top"] is not None:                    # fault dies out upward
            slip = slip / (1 + np.exp(-(z - f["top"]) / (0.04 * n)))
        label |= (np.abs(dist) < 0.8) & (np.abs(slip) > 1.0)
        hang = dist > 0
        z = np.where(hang, z - slip * dz, z)
        y = np.where(hang, y - slip * dy, y)
        x = np.where(hang, x - slip * dx, x)

    # ---- folding: vertical shift = Gaussian bumps growing with depth + planar dip ----
    def fold(zz, yy, xx, steep):
        shift = np.full_like(zz, rng.uniform(-5, 5))
        bumps = np.zeros_like(zz)
        for _ in range(rng.integers(1, 6)):
            cy, cx = rng.uniform(-0.2 * n, 1.2 * n, 2)
            s = rng.uniform(0.15, 0.45) * n
            bumps += rng.uniform(-0.15, 0.15) * n * np.exp(
                -((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s * s))
        shift += bumps * (rng.uniform(0.2, 1.0) + rng.uniform(0.0, 1.2) * zz / n)
        az = rng.uniform(0, 2 * np.pi)
        slope = rng.uniform(0, steep)
        return shift + slope * (np.sin(az) * (yy - n / 2) + np.cos(az) * (xx - n / 2))

    steep = rng.choice([0.3, 0.3, 1.0, 1.5])
    zsrc = z + fold(z, y, x, steep)

    # ---- chaotic interval bound to the layering: broken reflectors, no fault label ----
    if rng.random() < 0.3:
        zc, wz = rng.uniform(0.0, 1.0) * n, rng.uniform(0.06, 0.25) * n
        zsrc = zsrc + rng.uniform(1.5, 5.0) * _smooth_field(rng, n, rng.uniform(3, 8)) * \
            np.exp(-((zsrc - zc) / wz) ** 2)

    # ---- younger, unfaulted sequence above an unconformity ----
    if rng.random() < 0.25:
        ya, xa = ax[None, :, None], ax[None, None, :]
        surf = rng.uniform(0.15, 0.6) * n + rng.uniform(-0.25, 0.25) * (ya - n / 2) + \
            rng.uniform(-0.25, 0.25) * (xa - n / 2)
        above = z_out < surf
        yy, xx = np.broadcast_to(ya, z_out.shape), np.broadcast_to(xa, z_out.shape)
        zsrc = np.where(above, z_out + fold(z_out, yy, xx, 0.3) - 1.2 * n, zsrc)
        label &= ~above

    # ---- layered impedance sampled at the traced-back depth ----
    pad = 3 * n  # generous margin above and below
    log = _impedance_log(rng, n + 2 * pad)
    pos = np.clip((zsrc + pad) * FINE, 0, log.size - 2)
    i0 = pos.astype(np.int32)
    w = pos - i0
    imp = log[i0] * (1 - w) + log[i0 + 1] * w

    # ---- reflectivity and wavelet (frequency may drop with depth) ----
    refl = np.gradient(imp, axis=0)
    f1 = rng.uniform(0.06, 0.25)
    seis = ndi.convolve1d(refl, _wavelet(rng, f1), axis=0, mode="nearest")
    if rng.random() < 0.35:
        deep = ndi.convolve1d(refl, _wavelet(rng, f1 * rng.uniform(0.45, 0.8)), axis=0, mode="nearest")
        wt = (ax / (n - 1))[:, None, None]
        seis = seis * (1 - wt) + deep * wt * (seis.std() / (deep.std() + 1e-6))
    lat = rng.uniform(0.0, 1.1)
    if lat > 0.2:
        seis = ndi.gaussian_filter(seis, (0, lat, lat))

    # ---- amplitude variation, per-trace gain stripes, noise ----
    seis = seis * (1.0 + 0.45 * np.clip(_smooth_field(rng, n, n / 3), -2, 2))
    if rng.random() < 0.25:  # acquisition footprint
        g = 1 + rng.uniform(0.05, 0.3) * rng.normal(size=n).astype(np.float32)
        seis = seis * (g[None, :, None] if rng.random() < 0.5 else g[None, None, :])
    noise = ndi.gaussian_filter(rng.normal(size=seis.shape).astype(np.float32),
                                rng.uniform(0.5, 1.5))
    level = rng.uniform(0.6, 1.5) if rng.random() < 0.15 else rng.uniform(0.0, 0.6) ** 1.5
    seis = seis + noise * (level * seis.std() / (noise.std() + 1e-6))
    seis = (seis - seis.mean()) / (seis.std() + 1e-6)

    # ---- dead traces: an edge or corner of the survey with no data and no faults ----
    if rng.random() < 0.12:
        dead = np.zeros((n, n), bool)
        a, b = int(rng.uniform(0.5, 0.9) * n), int(rng.uniform(0.0, 0.7) * n)
        dead[a:, b:] = True
        if rng.random() < 0.5:
            dead = dead.T
        seis[:, dead] = 0.0
        label[:, ndi.binary_dilation(dead, iterations=2)] = False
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
