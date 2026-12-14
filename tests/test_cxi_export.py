import numpy as np
import pytest

h5py = pytest.importorskip('h5py')
from cdi_st.cxi import write_cxi, read_cxi, XU_TO_CXI


def _cube(n=24):
    x = np.arange(n) - n // 2
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
    sup = (np.abs(X) <= 5) & (np.abs(Y) <= 4) & (np.abs(Z) <= 3)
    return sup * np.exp(0.3j * X / 5.0), sup


def test_rejects_bad_shapes_and_values(tmp_path):
    obj, sup = _cube()
    f = str(tmp_path / 'a.cxi')
    with pytest.raises(ValueError):
        write_cxi(f, obj, sup[:-1])
    with pytest.raises(ValueError):
        write_cxi(f, obj[0], sup[0])
    bad = obj.copy(); bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        write_cxi(f, bad, sup)
    for v in ([1.0, 2.0], [1.0, 2.0, 3.0, 4.0], [1.0, -1.0, 1.0]):
        with pytest.raises(ValueError):
            write_cxi(f, obj, sup, voxel_size_nm=v)
    with pytest.raises(ValueError):
        write_cxi(f, obj, sup, voxel_size_nm=1.0, basis_nm=np.diag([2.0, 2.0, 2.0]))
    write_cxi(f, obj, sup, voxel_size_nm=1.5)
    assert np.allclose(read_cxi(f)['voxel_size_nm'], [1.5, 1.5, 1.5])


def test_lab_frame_axes_and_g_follow_cxi_convention(tmp_path):
    assert np.isclose(np.linalg.det(XU_TO_CXI), 1.0)
    n, h = 32, 2.0
    x = (np.arange(n) - n // 2) * h
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
    G = np.array([0.02, 0.05, 0.08])
    obj = np.zeros((n, n, n), complex)
    for p in ((10, 0, 0), (0, 0, 6), (0, 4, 0)):
        obj[n // 2 + p[0], n // 2 + p[1], n // 2 + p[2]] = 1.0
    obj += 0.1 * np.exp(-1j * (G[0] * X + G[1] * Y + G[2] * Z) * 10.0)
    f = str(tmp_path / 'lab.cxi')
    write_cxi(f, obj, np.ones(obj.shape), voxel_size_nm=h, G=G, frame='xrayutilities_lab')
    with h5py.File(f, 'r') as c:
        im = c['entry_1/image_1']
        assert im['data'].attrs['axes'] == 'z:y:x'
        d = im['data'][()]
        zc, yc, xc = (im[k][()] * 1e9 for k in ('z', 'y', 'x'))
        B = im['process_1/basis_vectors_nm'][()]
        Gc = im['process_1/G_vector_inv_A'][()]
    peaks = np.argwhere(np.abs(d) > 0.5)
    pos = {tuple(np.round([xc[k2], yc[k1], zc[k0]], 6)) for k0, k1, k2 in peaks}
    # downstream (x_xu) -> +z_cxi, up (z_xu) -> +y_cxi, y_xu -> +x_cxi
    assert pos == {(0.0, 0.0, 10 * h), (0.0, 6 * h, 0.0), (4 * h, 0.0, 0.0)}
    assert np.allclose(B, [[0, 0, h], [0, h, 0], [h, 0, 0]])
    assert np.allclose(Gc, XU_TO_CXI @ G)
    ph = np.unwrap(np.angle(d[:, n // 2 + 3, n // 2 + 3]))
    assert np.allclose(np.diff(ph)[2:-2], -Gc[2] * 10.0 * h, atol=1e-4)


def test_reader_paths_and_metadata(tmp_path):
    obj, sup = _cube()
    f = str(tmp_path / 'm.cxi')
    write_cxi(f, obj, sup, voxel_size_nm=[1.0, 2.0, 3.0], G=[0, 0, 2.5], frame='simulation_sample',
              meta=dict(energy_keV=10.0, material='Au', hkl=np.array([1, 1, 1])),
              process=dict(mode='refined', n_hio=500, shrink_wrap_threshold=0.2),
              results=dict(r_factor=0.04, fit='fits the data'))
    with h5py.File(f, 'r') as c:
        assert c['cxi_version'][()] == 150
        assert c['entry_1/data_1/data'].shape == obj.shape
        m = c['entry_1/image_1/mask'][()]
        assert set(np.unique(m)) == {0, 1} and np.array_equal(c['entry_1/image_1/support'][()], m)
        im = c['entry_1/image_1']
        assert im.attrs['signal'] == 'data' and im['data_type'][()].decode() == 'electron density'
        assert np.allclose(im['image_size'][()], np.array([3.0, 2.0, 1.0]) * 24e-9)
        assert np.isclose(c['entry_1/instrument_1/source_1/energy'][()], 10e3 * 1.602176634e-19)
        assert np.isclose(c['entry_1/instrument_1/source_1/wavelength'][()], 1.2398419843e-10)
    d = read_cxi(f)
    assert d['frame'] == 'simulation_sample' and np.array_equal(d['hkl'], [1, 1, 1])
    assert d['configuration']['mode'] == 'refined' and d['results']['fit'] == 'fits the data'
    silx = pytest.importorskip('silx.io.nxdata')
    import silx.io
    with silx.io.open(f) as s:
        assert silx.io.nxdata.is_valid_nxdata(s['entry_1/data_1'])
        assert silx.io.nxdata.get_default(s) is not None
