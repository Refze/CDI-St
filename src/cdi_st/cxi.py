from __future__ import annotations
import numpy as np


def write_cxi(path, obj, support=None, voxel_size_nm=None, basis_nm=None, G=None,
              program='CDI-ST', note=''):
    # CXI 1.5 layout of a reconstructed object, as PyNX writes it and cdiutils reads it:
    # entry_1/image_1/{data, mask, data_type, data_space, image_size, is_fft_shifted},
    # entry_1/data_1 links to image_1; geometry under image_1/process_1
    import h5py
    obj = np.asarray(obj).astype(np.complex64)
    vn = None if voxel_size_nm is None else np.resize(np.asarray(voxel_size_nm, float).ravel(), 3)
    with h5py.File(path, 'w') as f:
        f.create_dataset('cxi_version', data=150)
        e = f.create_group('entry_1')
        e.attrs['NX_class'] = 'NXentry'
        e.create_dataset('program_name', data=program)
        im = e.create_group('image_1')
        im.attrs['NX_class'] = 'NXdata'
        im.attrs['default'] = 'data'
        im.create_dataset('data', data=obj, compression='gzip')
        if support is not None:
            im.create_dataset('mask', data=(np.asarray(support) > 0.5).astype(np.int8), compression='gzip')
        im.create_dataset('data_type', data='electron density')
        im.create_dataset('data_space', data='real')
        im.create_dataset('is_fft_shifted', data=0)
        if vn is not None:
            im.create_dataset('image_size', data=vn * 1e-9 * np.array(obj.shape))
        pr = im.create_group('process_1')
        pr.attrs['NX_class'] = 'NXprocess'
        pr.create_dataset('program', data=program)
        pr.create_dataset('note', data=note or 'phase = -G.u (numpy FFT convention)')
        if vn is not None:
            pr.create_dataset('voxel_size_nm', data=vn)
        B = basis_nm if basis_nm is not None else (None if vn is None else np.diag(vn))
        if B is not None:
            d = pr.create_dataset('basis_vectors_nm', data=np.asarray(B, float))
            d.attrs['note'] = 'columns: real-space step per array index (axes 0, 1, 2)'
        if G is not None:
            pr.create_dataset('G_vector_inv_A', data=np.asarray(G, float))
        e['data_1'] = h5py.SoftLink('/entry_1/image_1')
    return path


def read_cxi(path):
    import h5py
    with h5py.File(path, 'r') as f:
        im = f['entry_1/image_1']
        out = {'object': im['data'][()]}
        if 'mask' in im: out['support'] = im['mask'][()]
        pr = im.get('process_1')
        if pr is not None:
            for k in ('voxel_size_nm', 'basis_vectors_nm', 'G_vector_inv_A'):
                if k in pr: out[k] = pr[k][()]
    return out
