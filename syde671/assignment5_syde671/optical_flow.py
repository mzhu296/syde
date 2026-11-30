"""SYDE 671 Assignment 5 - Lucas-Kanade and Horn-Schunck optical flow."""
import re
import numpy as np
from scipy.ndimage import uniform_filter, convolve, gaussian_filter


def load_gray(path):
    """Load an image as grayscale float64 in [0, 1]."""
    with open(path, "rb") as f:
        data = f.read()
    m = re.match(rb"(P[56])\s+(\d+)\s+(\d+)\s+(\d+)\s", data)
    magic, W, H, maxval = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
    ch = 3 if magic == b"P6" else 1
    dt = ">u2" if maxval > 255 else np.uint8  # corridor PGMs are 16-bit big-endian
    img = np.frombuffer(data, dtype=dt, offset=m.end(), count=W * H * ch).astype(np.float64)
    img = img.reshape(H, W, ch)
    if ch == 3:  # ITU-R 601 luma
        img = img @ np.array([0.299, 0.587, 0.114])
    else:
        img = img[..., 0]
    return img / maxval


def gradients(I1, I2, sigma=1.0):
    """Spatial gradients (averaged over both frames) and temporal difference.

    Both frames are lightly Gaussian-smoothed first so that the finite
    differences are not dominated by pixel noise / quantisation.
    """
    if sigma > 0:
        I1, I2 = gaussian_filter(I1, sigma), gaussian_filter(I2, sigma)
    Ix1, Iy1 = np.gradient(I1, axis=1), np.gradient(I1, axis=0)
    Ix2, Iy2 = np.gradient(I2, axis=1), np.gradient(I2, axis=0)
    Ix, Iy = 0.5 * (Ix1 + Ix2), 0.5 * (Iy1 + Iy2)
    It = I2 - I1
    return Ix, Iy, It


def optical_flow(I1, I2, windowSize, tau=0.01, sigma=1.0):
    """Single-scale Lucas-Kanade optical flow.

    I1, I2     : grayscale images in [0, 1] at t=1 and t=2
    windowSize : (width, height) of the integration window
    tau        : pixels whose smallest eigenvalue of the window-summed matrix
                 A^T A is below tau get no flow (u=v=nan)
    Returns u, v (x and y components, in pixels/frame).
    """
    w, h = windowSize
    Ix, Iy, It = gradients(I1, I2, sigma)

    # Window *sums* of the entries of A^T A and A^T b (uniform_filter gives the
    # mean, so multiply by the window area).
    box = lambda a: uniform_filter(a, size=(h, w), mode="constant") * (w * h)
    Sxx, Sxy, Syy = box(Ix * Ix), box(Ix * Iy), box(Iy * Iy)
    Sxt, Syt = box(Ix * It), box(Iy * It)

    # Smallest eigenvalue of [[Sxx, Sxy], [Sxy, Syy]] in closed form.
    tr, det = Sxx + Syy, Sxx * Syy - Sxy ** 2
    lam_min = 0.5 * (tr - np.sqrt(np.maximum(tr ** 2 - 4 * det, 0)))

    valid = lam_min > tau
    det_safe = np.where(valid, det, 1.0)
    u = (-Syy * Sxt + Sxy * Syt) / det_safe
    v = (Sxy * Sxt - Sxx * Syt) / det_safe
    u[~valid], v[~valid] = np.nan, np.nan
    return u, v


_HS_KERNEL = np.array([[1, 2, 1], [2, 0, 2], [1, 2, 1]]) / 12.0  # HS weighted average


def horn_schunck(I1, I2, lam=150.0, n_iter=2000, sigma=1.0, lam_in_255_units=True):
    """Horn-Schunck optical flow.

    Minimises  sum (Ix u + Iy v + It)^2 + lam * (|grad u|^2 + |grad v|^2)
    with Jacobi iterations  u = ubar - Ix (Ix ubar + Iy vbar + It)/(lam + Ix^2 + Iy^2).

    The images are in [0, 1] but the suggested lam=150 only makes sense for
    0-255 intensities (with [0,1] data Ix^2 ~ 1e-4 << 150 and the flow collapses
    to zero).  With lam_in_255_units=True, lam is therefore rescaled by 1/255^2,
    which is exactly equivalent to running on 0-255 images.
    """
    if lam_in_255_units:
        lam = lam / 255.0 ** 2
    Ix, Iy, It = gradients(I1, I2, sigma)
    u, v = np.zeros_like(I1), np.zeros_like(I1)
    denom = lam + Ix ** 2 + Iy ** 2
    for _ in range(n_iter):
        ub = convolve(u, _HS_KERNEL, mode="nearest")
        vb = convolve(v, _HS_KERNEL, mode="nearest")
        t = (Ix * ub + Iy * vb + It) / denom
        u, v = ub - Ix * t, vb - Iy * t
    return u, v
