from __future__ import annotations
import numpy as np
from scipy.special import ellipk, elliprj

# numpy's forward FFT has the kernel exp(-iq.r), so the object whose transform is the
# measured pattern is rho*exp(-iG.u): phi = -G.u (Carnis et al., Sci. Rep. 9, 17357, 2019)
PHASE_SIGN = -1.0


def g_vector(cfg, hkl):
    return np.asarray(hkl, float) @ cfg.reciprocal_lattice_vectors


def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if n < 1e-12: raise ValueError("zero-length vector")
    return v / n


def lattice_translations(cfg, n_max=2, tol=1e-3):
    M = cfg.lattice_vectors_cartesian
    f = np.asarray(cfg.BASIS_COORDS, float) % 1.0
    sp = list(cfg.SPECIES_PER_SITE)
    cents = []
    for k in range(len(f)):
        if sp[k] != sp[0]: continue
        t = (f[k] - f[0]) % 1.0
        ok = True
        for j in range(len(f)):
            d = (f + 0.0 - (f[j] + t)) % 1.0
            d = np.minimum(d, 1.0 - d)
            hit = np.where(np.all(d < tol, axis=1))[0]
            if not any(sp[h] == sp[j] for h in hit): ok = False; break
        if ok and not any(np.all(np.minimum((t - c) % 1.0, 1.0 - (t - c) % 1.0) < tol) for c in cents):
            cents.append(t)
    rng = np.arange(-n_max, n_max + 1)
    n = np.stack(np.meshgrid(rng, rng, rng, indexing='ij'), -1).reshape(-1, 3)
    frac = np.concatenate([n + c for c in cents])
    frac = frac[np.linalg.norm(frac, axis=1) > tol]
    cart = frac @ M
    L = np.linalg.norm(cart, axis=1)
    o = np.lexsort((frac[:, 2], frac[:, 1], frac[:, 0], np.round(L, 6)))
    return cart[o], frac[o], L[o]


def shells(L, tol=1e-4):
    out, start = [], 0
    for i in range(1, len(L) + 1):
        if i == len(L) or L[i] - L[start] > tol * max(L[start], 1.0):
            out.append(slice(start, i)); start = i
    return out


def shortest_along(cfg, direction, n_max=3):
    cart, frac, L = lattice_translations(cfg, n_max=n_max)
    d = _unit(direction)
    par = np.abs(cart @ d - L) < 1e-6 * np.maximum(L, 1.0)
    return float(L[par].min()) if par.any() else None


def dislocation_frame(b, xi):
    z = _unit(xi); b = np.asarray(b, float)
    bs = float(b @ z); bev = b - bs * z; be = float(np.linalg.norm(bev))
    if be > 1e-9 * max(np.linalg.norm(b), 1e-12):
        x = bev / be
    else:
        a = np.eye(3)[int(np.argmin(np.abs(z)))]
        x = _unit(a - (a @ z) * z)
    return x, np.cross(z, x), z, be, bs


def dislocation_displacement(X, Y, Z, b, xi, origin, nu):
    # isotropic infinite-medium field of a straight dislocation (Hirth & Lothe 1982),
    # returned as Cartesian components; the core is clamped at r0 = |b|/2
    x_, y_, z_, be, bs = (v.tolist() if hasattr(v, 'tolist') else v for v in dislocation_frame(b, xi))
    origin = [float(v) for v in origin]
    dx, dy, dz = X - origin[0], Y - origin[1], Z - origin[2]
    x = dx * x_[0] + dy * x_[1] + dz * x_[2]
    y = dx * y_[0] + dy * y_[1] + dz * y_[2]
    r02 = (0.5 * float(np.linalg.norm(np.asarray(b, float)))) ** 2
    r2 = np.maximum(x * x + y * y, r02)
    th = np.arctan2(y, x)
    ux = (be / (2 * np.pi)) * (th + x * y / (2 * (1 - nu) * r2))
    uy = -(be / (2 * np.pi)) * ((1 - 2 * nu) / (4 * (1 - nu)) * np.log(r2 / r02)
                                + (x * x - y * y) / (4 * (1 - nu) * r2))
    uz = (bs / (2 * np.pi)) * th
    return tuple(ux * x_[i] + uy * y_[i] + uz * z_[i] for i in range(3))


def loop_solid_angle(X, Y, Z, center, normal, R):
    # exact solid angle of a circular loop (Paxton 1959, Pi via Carlson's R_J),
    # signed so it jumps by 4pi across the loop disc
    n = _unit(normal).tolist(); center = [float(v) for v in center]; R = float(R)
    dx, dy, dz = X - center[0], Y - center[1], Z - center[2]
    z = dx * n[0] + dy * n[1] + dz * n[2]
    rho = np.sqrt(np.maximum(dx * dx + dy * dy + dz * dz - z * z, 0.0))
    az = np.abs(z)
    s = (R + rho) ** 2 + z * z
    m = np.clip(4 * R * rho / s, 0.0, 1.0 - 1e-12)
    nn = np.clip(4 * R * rho / np.maximum((R + rho) ** 2, 1e-300), 0.0, 1.0 - 1e-12)
    K = ellipk(m)
    Pi = K + (nn / 3.0) * elliprj(0.0, 1.0 - m, 1.0, 1.0 - nn)
    f = 2 * az / np.sqrt(s)
    w = (R - rho) / (R + rho + 1e-300)
    om = np.where(rho < R, 2 * np.pi - f * (K + w * Pi), -f * (K + w * Pi))
    on_rim = np.abs(rho - R) < 1e-9 * R
    om = np.where(on_rim, np.pi - f * K, om)
    return np.sign(z) * om


def legacy_vectors(dc, cfg):
    b = dc.b_angstrom if dc.b_angstrom else cfg.LATTICE_A
    ax = {'Z': 2, 'Y': 1, 'X': 0}[dc.line_dir]
    e = np.eye(3)
    # the old 'Y' code used the left-handed (x, z) plane; xi = -Y reproduces it
    xi = {'Z': e[2], 'Y': -e[1], 'X': e[0]}[dc.line_dir]
    ee = e[1] if dc.line_dir == 'X' else e[0]
    if dc.dtype == 'edge': bv = b * ee
    elif dc.dtype == 'screw': bv = b * e[ax]
    else:
        be = dc.b_edge if dc.b_edge else b * .866
        bs = dc.b_screw if dc.b_screw else b * .5
        bv = be * ee + bs * e[ax]
    return bv, xi


def dislocation_origin(dc, center, ext, b, xi):
    if getattr(dc, 'b_vec', None) is not None and getattr(dc, 'line_vec', None) is not None:
        x_, y_, _, _, _ = dislocation_frame(b, xi)
        L = float(np.mean(ext))
        return center + (dc.pos_frac[0] - .5) * L * x_ + (dc.pos_frac[1] - .5) * L * y_
    a0, a1 = {'Z': (0, 1), 'Y': (0, 2), 'X': (1, 2)}[dc.line_dir]
    o = np.array(center, float)
    o[a0] += (dc.pos_frac[0] - .5) * ext[a0]
    o[a1] += (dc.pos_frac[1] - .5) * ext[a1]
    return o


def dislocation_vectors(dc, cfg):
    if getattr(dc, 'b_vec', None) is not None and getattr(dc, 'line_vec', None) is not None:
        return np.asarray(dc.b_vec, float), _unit(dc.line_vec)
    return legacy_vectors(dc, cfg)
