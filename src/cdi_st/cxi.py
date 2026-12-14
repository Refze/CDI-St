from __future__ import annotations
import datetime
import numpy as np

# xrayutilities lab (x downstream, z up, y = z cross x) to CXI lab (z downstream, y up,
# x = y cross z); both right-handed, so this is a relabelling, not a mirror
XU_TO_CXI = np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
FRAMES = {
    'xrayutilities_lab': 'orthogonalised object, stored in CXI lab axes z:y:x (z downstream, y up)',
    'simulation_sample': 'Cartesian sample frame of the CDI-St simulation, array axes 0, 1, 2',
    'unknown': 'orientation of the array axes is not known',
}


def _vector(v, n, name):
    a = np.asarray(v, float).ravel()
    if a.size == 1: a = np.repeat(a, n)
    if a.size != n:
        raise ValueError(f"{name} needs 1 or {n} values, got {a.size}")
    if not np.all(np.isfinite(a)) or np.any(a <= 0):
        raise ValueError(f"{name} must be finite and positive, got {a}")
    return a


def _put(g, name, value, units=None, note=None):
    if value is None: return None
    if isinstance(value, (str, bytes)):
        d = g.create_dataset(name, data=np.bytes_(value if isinstance(value, bytes) else value.encode('utf-8')))
    else:
        d = g.create_dataset(name, data=np.asarray(value))
    if units: d.attrs['units'] = units
    if note: d.attrs['note'] = note
    return d


def write_cxi(path, obj, support=None, voxel_size_nm=None, basis_nm=None, G=None,
              program='CDI-ST', note='', frame='unknown', meta=None, process=None, results=None):
    # CXI 1.5 Image layout as PyNX writes it (entry_1/image_1, entry_1/data_1 -> image_1).
    # mask and support hold the support as 0/1 (PyNX convention), not the CXI bit flags.
    import h5py
    obj = np.asarray(obj)
    if obj.ndim != 3:
        raise ValueError(f"object must be 3D, got shape {obj.shape}")
    if not np.all(np.isfinite(obj)):
        raise ValueError("object contains NaN or Inf")
    obj = obj.astype(np.complex64)
    sup = None
    if support is not None:
        sup = np.asarray(support)
        if sup.shape != obj.shape:
            raise ValueError(f"support shape {sup.shape} differs from object shape {obj.shape}")
        sup = (sup > 0.5).astype(np.uint8)
    B = None
    if basis_nm is not None:
        B = np.asarray(basis_nm, float)
        if B.shape != (3, 3) or not np.all(np.isfinite(B)) or abs(np.linalg.det(B)) < 1e-12:
            raise ValueError(f"basis_nm must be a finite, non-singular 3x3 matrix, got shape {B.shape}")
    vn = None
    if voxel_size_nm is not None:
        vn = _vector(voxel_size_nm, 3, 'voxel_size_nm')
        if B is not None and not np.allclose(np.linalg.norm(B, axis=0), vn, rtol=1e-3):
            raise ValueError("voxel_size_nm does not match the lengths of the basis_nm columns")
    elif B is not None:
        vn = np.linalg.norm(B, axis=0)
    if B is None and vn is not None:
        B = np.diag(vn)
    if G is not None:
        G = np.asarray(G, float).ravel()
        if G.size != 3 or not np.all(np.isfinite(G)):
            raise ValueError(f"G needs 3 finite values, got {G}")
    if frame not in FRAMES:
        raise ValueError(f"frame must be one of {sorted(FRAMES)}")
    meta = dict(meta or {})

    lab = frame == 'xrayutilities_lab'
    if lab:
        # stored axis 0 = x_xu (z_cxi), 1 = z_xu (y_cxi), 2 = y_xu (x_cxi)
        p = [0, 2, 1]
        obj = obj.transpose(p)
        sup = None if sup is None else sup.transpose(p)
        Bs = None if B is None else (XU_TO_CXI @ B)[:, p]
        vs = None if vn is None else vn[p]
        Gs = None if G is None else XU_TO_CXI @ G
        names = ('z', 'y', 'x')
    else:
        Bs, vs, Gs, names = B, vn, G, ('axis_0', 'axis_1', 'axis_2')
    now = datetime.datetime.now().astimezone().isoformat(timespec='seconds')

    with h5py.File(path, 'w') as f:
        f.attrs['default'] = 'entry_1'
        f.attrs['creator'] = program
        f.attrs['file_time'] = now
        f.attrs['HDF5_Version'] = h5py.version.hdf5_version
        f.attrs['h5py_version'] = h5py.version.version
        f.create_dataset('cxi_version', data=150)
        e = f.create_group('entry_1')
        e.attrs['NX_class'] = 'NXentry'
        e.attrs['default'] = 'data_1'
        _put(e, 'program_name', program)
        _put(e, 'start_time', now)
        if meta.get('material'):
            s = e.create_group('sample_1')
            s.attrs['NX_class'] = 'NXsample'
            _put(s, 'name', str(meta['material']))
        if meta.get('energy_keV'):
            ins = e.create_group('instrument_1')
            ins.attrs['NX_class'] = 'NXinstrument'
            if meta.get('beamline'): _put(ins, 'name', str(meta['beamline']))
            so = ins.create_group('source_1')
            so.attrs['NX_class'] = 'NXsource'
            ek = float(meta['energy_keV'])
            _put(so, 'energy', ek * 1e3 * 1.602176634e-19, 'J')
            _put(so, 'wavelength', 12.398419843320026 / ek * 1e-10, 'm')

        im = e.create_group('image_1')
        im.attrs['NX_class'] = 'NXdata'
        im.attrs['signal'] = 'data'
        d = im.create_dataset('data', data=obj, compression='gzip', shuffle=True)
        d.attrs['interpretation'] = 'image'
        if vs is not None:
            d.attrs['axes'] = ':'.join(names)
        if sup is not None:
            m = im.create_dataset('mask', data=sup, compression='gzip', shuffle=True)
            m.attrs['note'] = 'support of the object: 1 inside, 0 outside (PyNX convention)'
            im['support'] = m
        _put(im, 'data_type', 'electron density')
        _put(im, 'data_space', 'real')
        im.create_dataset('dimensionality', data=3)
        im.create_dataset('is_fft_shifted', data=0)
        if vs is not None:
            im.attrs['axes'] = list(names)
            for i, nm in enumerate(names):
                n = obj.shape[i]
                _put(im, nm, (np.arange(n) - n // 2) * vs[i] * 1e-9, 'm',
                     'voxel centres along this array axis, origin at index n//2')
            # width, height, depth: the implicit CXI axes are z:y:x, so array axis 2 first
            _put(im, 'image_size', (vs * 1e-9 * np.array(obj.shape))[::-1], 'm')

        pr = im.create_group('process_1')
        pr.attrs['NX_class'] = 'NXprocess'
        _put(pr, 'program', program)
        _put(pr, 'date', now)
        _put(pr, 'note', note or 'phase = -G.u, numpy FFT convention (exp(-i q.r) forward)')
        _put(pr, 'frame', frame)
        _put(pr, 'frame_description', FRAMES[frame])
        if vs is not None:
            _put(pr, 'voxel_size_nm', vs, 'nm', 'per stored array axis')
        if Bs is not None:
            _put(pr, 'basis_vectors_nm', Bs, 'nm',
                 'columns: real-space step per stored array index, CXI lab coordinates (x, y, z)' if lab
                 else f'columns: real-space step per stored array index, {frame} frame')
        if Gs is not None:
            _put(pr, 'G_vector_inv_A', Gs, '1/angstrom',
                 'CXI lab coordinates (x, y, z)' if lab else f'{frame} frame, same axes as basis_vectors_nm')
        if lab and G is not None:
            _put(pr, 'G_vector_xrayutilities_inv_A', G, '1/angstrom', 'xrayutilities lab coordinates (x, y, z)')
        for k in ('hkl', 'oversampling', 'q_bragg_inv_A', 'energy_keV', 'detector_distance_m',
                  'pixel_size_um', 'source'):
            if meta.get(k) is not None:
                _put(pr, k, meta[k])
        for name, items in (('configuration', process), ('results', results)):
            if items:
                c = pr.create_group(name)
                c.attrs['NX_class'] = 'NXcollection'
                for k, v in items.items():
                    if v is not None: _put(c, k, v)
        e['data_1'] = h5py.SoftLink('/entry_1/image_1')
    return path


def read_cxi(path):
    import h5py

    def _v(x):
        x = x[()]
        return x.decode() if isinstance(x, bytes) else x

    with h5py.File(path, 'r') as f:
        im = f['entry_1/image_1']
        out = {'object': im['data'][()]}
        for k in ('support', 'mask'):
            if k in im:
                out['support'] = im[k][()]; break
        pr = im.get('process_1')
        if pr is not None:
            for k in ('voxel_size_nm', 'basis_vectors_nm', 'G_vector_inv_A', 'frame', 'hkl'):
                if k in pr: out[k] = _v(pr[k])
            for g in ('configuration', 'results'):
                if g in pr: out[g] = {k: _v(pr[g][k]) for k in pr[g]}
    if 'support' in out and out['support'].shape != out['object'].shape:
        raise ValueError("support and object shapes differ")
    return out
