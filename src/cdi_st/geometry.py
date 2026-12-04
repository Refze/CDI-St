from __future__ import annotations
import numpy as np

# Diffractometers in the xrayutilities lab frame: x along the beam, z up, y = z cross x.
# Circles are listed outermost first, as QConversion expects. ID01 and P10 follow
# the cdiutils definitions (Atlan et al., J. Appl. Cryst. 56, 2023).
PRESETS = {
    'ID01': {
        'sample_circles': ['y-', 'z-'], 'sample_motors': ['eta', 'phi'],
        'detector_circles': ['z-', 'y-'], 'detector_motors': ['nu', 'delta'],
        'pixel_dirs': ('z-', 'y+'), 'beam': [1, 0, 0],
        'pixel_um': 55.0, 'energy_motor': ('nrj', 1000.0),
    },
    'P10': {
        'sample_circles': ['y-', 'z-'], 'sample_motors': ['om', 'phi'],
        'detector_circles': ['z+', 'y-'], 'detector_motors': ['gam', 'del'],
        'pixel_dirs': ('z-', 'y-'), 'beam': [1, 0, 0],
        'pixel_um': 75.0, 'energy_motor': ('fmbenergy', 1.0),
    },
}

ID01_DEFAULTS = {'energy_keV': 13.0, 'cch': (207.11, 167.86), 'chpdeg': 406.3}


def preset(name):
    key = str(name).upper()
    if key not in PRESETS:
        raise ValueError(
            f"Unsupported diffractometer '{name}'. Supported: {', '.join(PRESETS)}. "
            "Other beamlines need their sample and detector circles, rotation senses, "
            "detector pixel directions, distance, pixel size and direct-beam pixel.")
    return PRESETS[key]


def q_arrays(name, energy_eV, sample_angles, detector_angles, cch, nch,
             distance_m=None, pixel_um=None, chpdeg=None, detrot=0.0,
             tiltazimuth=0.0, tilt=0.0, roi=None):
    import xrayutilities as xu
    g = preset(name)
    qc = xu.experiment.QConversion(g['sample_circles'], g['detector_circles'], g['beam'],
                                   en=float(energy_eV))
    kw = dict(detrot=detrot, tiltazimuth=tiltazimuth, tilt=tilt)
    if roi is not None:
        kw['roi'] = [int(r) for r in roi]
    if distance_m:
        p = 1e-6 * float(pixel_um or g['pixel_um'])
        kw.update(distance=float(distance_m), pwidth1=p, pwidth2=p)
    elif chpdeg:
        kw.update(chpdeg1=float(chpdeg), chpdeg2=float(chpdeg))
    else:
        raise ValueError("Give the detector distance (with the pixel size) or channels per degree")
    qc.init_area(g['pixel_dirs'][0], g['pixel_dirs'][1], cch1=float(cch[0]), cch2=float(cch[1]),
                 Nch1=int(nch[0]), Nch2=int(nch[1]), **kw)
    ang = [np.atleast_1d(np.asarray(a, float)) for a in list(sample_angles) + list(detector_angles)]
    n = max(len(a) for a in ang)
    ang = [np.full(n, a[0]) if len(a) == 1 else a for a in ang]
    qx, qy, qz = qc.area(*ang, deg=True)
    return np.stack([qx, qy, qz], -1)


def sampling_matrix(q, index):
    # columns: dq/d(index) along array axes 0, 1, 2 at `index`, central differences
    idx = [int(i) for i in index]
    B = np.zeros((3, 3))
    for ax in range(3):
        lo, hi = list(idx), list(idx)
        n = q.shape[ax]
        lo[ax] = max(idx[ax] - 1, 0); hi[ax] = min(idx[ax] + 1, n - 1)
        if hi[ax] == lo[ax]:
            raise ValueError(f"axis {ax} has a single sample: no q step along it")
        B[:, ax] = (q[tuple(hi)] - q[tuple(lo)]) / (hi[ax] - lo[ax])
    return B


def real_space_steps(B, shape):
    # columns: real-space step per array index of the reconstructed object; with the
    # DFT kernel exp(-2pi i n.m/N), (B n).(A m) = 2pi sum n_i m_i / N_i
    return 2 * np.pi * np.linalg.inv(np.asarray(B, float) @ np.diag(np.asarray(shape, float))).T


def voxel_size_nm(A_angstrom):
    return np.linalg.norm(np.asarray(A_angstrom, float), axis=0) / 10.0


def energy_from_header(header_motors, name='ID01'):
    m, scale = preset(name)['energy_motor']
    v = (header_motors or {}).get(m)
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v * scale if v > 0 else None
