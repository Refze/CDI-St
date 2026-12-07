from __future__ import annotations
import numpy as np
from .defects import PHASE_SIGN


def phase_gradient(psi, sup, spacing=(1.0, 1.0, 1.0)):
    # grad(phi) from neighbour products angle(psi[i+1] conj(psi[i-1])) / 2h: no
    # unwrapping, exact for any phase step below pi, no division by |psi|. Valid where
    # both neighbours are inside the support, so the surface layer is excluded.
    psi = np.asarray(psi)
    sup = np.asarray(sup) > 0.5
    g = np.zeros((3,) + psi.shape, np.float32)
    ok = sup.copy()
    for ax in range(3):
        f = np.roll(psi, -1, ax) * np.conj(np.roll(psi, 1, ax))
        g[ax] = np.angle(f) / (2.0 * float(spacing[ax]))
        ok &= np.roll(sup, -1, ax) & np.roll(sup, 1, ax)
        e = [slice(None)] * 3
        e[ax] = 0; ok[tuple(e)] = False
        e[ax] = -1; ok[tuple(e)] = False
    g[:, ~ok] = 0.0
    return g, ok


def particle_mask(psi, sup, frac=0.3):
    # support voxels whose |rho| reaches frac of its 99th percentile: the rim's phase is noise
    a = np.abs(np.asarray(psi))
    sup = np.asarray(sup) > 0.5
    if not frac or not sup.any(): return sup
    return sup & (a >= frac * float(np.percentile(a[sup], 99)))


def strain_along_G(psi, sup, spacing_A, G, amp_frac=0.3):
    # signed strain component along G: eps = d(u.G/|G|)/ds with phi = PHASE_SIGN*G.u,
    # so eps = (1/(PHASE_SIGN*|G|)) dphi/ds; spacing in A, G in 1/A, same frame as the axes
    G = np.asarray(G, float)
    Gn = float(np.linalg.norm(G))
    if Gn <= 0: raise ValueError("G must be non-zero")
    sup = particle_mask(psi, sup, amp_frac)
    g, ok = phase_gradient(psi, sup, spacing_A)
    d = sum(float(G[i] / Gn) * g[i] for i in range(3))
    eps = (d / (PHASE_SIGN * Gn)).astype(np.float32)
    eps[~ok] = 0.0
    return eps, ok


def grad_phase_magnitude(psi, sup, spacing=(1.0, 1.0, 1.0)):
    g, ok = phase_gradient(psi, sup, spacing)
    return np.sqrt((g ** 2).sum(0)).astype(np.float32), ok
