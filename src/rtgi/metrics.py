"""Image errors against a reference. All inputs are linear HDR, H x W x 3."""

import numpy as np


def relmse(x, r, trim=0.001, eps=None, mask=None):
    """Mean of (x - r)^2 / (r^2 + eps^2) over pixels, dropping the worst `trim` share (fireflies). eps = 1% of the mean reference luminance."""
    e = (0.01 * float(r.mean())) if eps is None else eps
    q = (((x - r) ** 2) / (r**2 + e**2)).mean(-1)
    q = q[mask] if mask is not None else q.ravel()
    if trim:
        k = int(len(q) * (1 - trim))
        q = np.partition(q, k - 1)[:k]
    return float(q.mean())


def rel_bias(x, r):
    return float(x.mean() / r.mean() - 1)


def smape(x, r):
    return float((np.abs(x - r) / (np.abs(x) + np.abs(r) + 0.01 * r.mean())).mean())


def tonemap(x, exposure=1.0):
    y = np.maximum(x, 0) * exposure
    y = y * (2.51 * y + 0.03) / (y * (2.43 * y + 0.59) + 0.14)
    y = np.clip(y, 0, 1)
    return np.where(y <= 0.0031308, 12.92 * y, 1.055 * y ** (1 / 2.4) - 0.055)
