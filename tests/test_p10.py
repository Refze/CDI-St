import numpy as np
import pytest

pytest.importorskip('xrayutilities')
h5py = pytest.importorskip('h5py')

E_EV, DEL, D_M, STEP, NF = 10000.0, 30.0, 1.8, 0.01, 41


def _scan(tmp):
    z, y, x = np.meshgrid(np.arange(NF), np.arange(300), np.arange(300), indexing='ij')
    vol = (5000 * np.exp(-((z - 20) ** 2 / 18 + (y - 150) ** 2 / 50 + (x - 150) ** 2 / 50))).astype(np.uint32) + 1
    h5 = tmp / 'scan_00001_master.h5'
    with h5py.File(h5, 'w') as f:
        f.create_dataset('/entry/data/data', data=vol)
    om = 15.0 + STEP * (np.arange(NF) - 20)
    with open(tmp / 'scan_00001.fio', 'w') as f:
        f.write(f"!\n%c\ndscan om -0.2 0.2 40 1.0\n!\n%p\nfmbenergy = {E_EV}\ndel = {DEL}\ngam = 0.0\n"
                "phi = 0.0\nom = 15.0\n!\n%d\n Col 1 om DOUBLE\n")
        for v in om:
            f.write(f" {v:.5f}\n")
    return str(h5)


def test_p10_voxel_size(tmp_path):
    import io, contextlib
    from cdi_st.nn_experimental_loader import p10_h5_to_npz
    h5 = _scan(tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        res = p10_h5_to_npz(h5, str(tmp_path / 'o.npz'), target_size=32, detector_distance_m=D_M, cch=(150, 150))
    z = np.load(tmp_path / 'o.npz')
    k = 2 * np.pi * E_EV / 12398.419843320026
    assert np.linalg.norm(z['q_peak_inv_A']) == pytest.approx(2 * k * np.sin(np.radians(DEL / 2)), rel=1e-6)
    det = 2 * np.pi / (32 * k * 75e-6 / D_M) / 10
    rock = 2 * np.pi / (32 * np.linalg.norm(z['q_peak_inv_A']) * np.radians(STEP)) / 10
    vn = res['voxel_size_nm']
    assert vn[0] == pytest.approx(rock, rel=0.1) and vn[1] == pytest.approx(det, rel=0.1)
    assert vn[2] == pytest.approx(det, rel=0.1)


def test_p10_without_distance_is_flagged(tmp_path):
    import io, contextlib
    from cdi_st.nn_experimental_loader import p10_h5_to_npz
    h5 = _scan(tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        res = p10_h5_to_npz(h5, str(tmp_path / 'o.npz'), target_size=32)
    assert res['voxel_size_nm'] is None and any('distance' in w for w in res['warnings'])
