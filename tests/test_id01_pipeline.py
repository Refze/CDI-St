import os
import numpy as np
import pytest

xu = pytest.importorskip('xrayutilities')
pytest.importorskip('silx')

from cdi_st import geometry as geo
from cdi_st.defects import PHASE_SIGN as S

E_KEV, D_M, PIX, CCH = 9.0, 1.0, 55.0, (150.0, 380.0)
N, R_A, EPS0 = 64, 4000.0, 1e-4


def _write_edf(path, a):
    a = np.asarray(a, np.uint32)
    rows, cols = a.shape
    h = ("{\nHeaderID = EH:000001:000000:000000 ;\nImage = 1 ;\nByteOrder = LowByteFirst ;\n"
         f"DataType = UnsignedLong ;\nDim_1 = {cols} ;\nDim_2 = {rows} ;\nSize = {a.nbytes} ;\n")
    h += " " * (512 - (len(h) + 2) % 512) + "}\n"
    with open(path, 'wb') as f:
        f.write(h.encode())
        f.write(a.astype('<u4').tobytes())


def _scan(tmp):
    lam = 12.398419843320026 / E_KEV
    d111 = 3.924 / np.sqrt(3)
    th = np.degrees(np.arcsin(lam / (2 * d111)))
    deta = 0.005
    eta = th + deta * (np.arange(N) - N // 2)
    lo = [int(CCH[0]) - N // 2, int(CCH[1]) - N // 2]
    q = geo.q_arrays('ID01', E_KEV * 1000, [eta, np.zeros(N)], [np.zeros(N), np.full(N, 2 * th)],
                     CCH, (516, 516), distance_m=D_M, pixel_um=PIX,
                     roi=(lo[0], lo[0] + N, lo[1], lo[1] + N))
    c = (N // 2,) * 3
    B = geo.sampling_matrix(q, c)
    A = geo.real_space_steps(B, (N,) * 3)
    G = q[c]
    m = np.stack(np.meshgrid(*[np.arange(N) - N // 2] * 3, indexing='ij'), -1)
    r = m @ A.T
    rr = np.linalg.norm(r, axis=-1)
    rho = (rr < R_A).astype(float)
    u = EPS0 * (rr / R_A)[..., None] * r                  # radial model, u = eps0 (|r|/R) r
    psi = rho * np.exp(1j * S * (u @ G))
    I = np.abs(np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(psi)))) ** 2
    I = np.round(I / I.max() * 2e6)
    os.makedirs(tmp / 'edf', exist_ok=True)
    for i in range(N):
        fr = np.zeros((516, 516))
        fr[lo[0]:lo[0] + N, lo[1]:lo[1] + N] = I[i]
        _write_edf(str(tmp / 'edf' / f'img_{100 + i:05d}.edf'), fr)
    with open(tmp / 's.spec', 'w') as f:
        f.write("#F s.spec\n#E 0\n#D Mon Jan 01 00:00:00 2024\n#O0 eta  phi  nu  del  nrj\n\n")
        f.write(f"#S 1  ascan eta {eta[0]:.5f} {eta[-1]:.5f} {N - 1} 0.1\n#D Mon Jan 01 00:00:00 2024\n")
        f.write(f"#P0 {th:.6f} 0 0 {2 * th:.6f} {E_KEV}\n#N 3\n#L eta  mpx4inr  mon\n")
        for i in range(N):
            f.write(f"{eta[i]:.6f} {100 + i} 1000\n")
    return A, G, rho, r


@pytest.fixture(scope='module')
def converted(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('id01')
    A, G, rho, r = _scan(tmp)
    from cdi_st.nn_experimental_loader import spec_edf_to_npz
    out = str(tmp / 'scan.npz')
    res = spec_edf_to_npz(str(tmp / 's.spec'), 1, str(tmp / 'edf'), out, target_size=N,
                          edf_template_name='img_%05d.edf', cch=CCH, detector_distance_m=D_M, pixel_um=PIX)
    return A, G, rho, r, res, out


def test_energy_from_header_and_geometry(converted):
    A, G, rho, r, res, out = converted
    z = np.load(out)
    assert float(z['energy_keV']) == pytest.approx(E_KEV)
    assert np.abs(z['A_nm'] - A / 10).max() < 2e-3 * np.abs(A / 10).max()
    assert np.linalg.norm(z['q_bragg_inv_A'] - G) < 2e-3 * np.linalg.norm(G)
    assert np.allclose(z['voxel_size_nm'], np.linalg.norm(A, axis=0) / 10, rtol=2e-3)
    assert not res['warnings']


def test_defaults_are_flagged(tmp_path):
    import io, contextlib
    A, G, rho, r = _scan(tmp_path)
    from cdi_st.nn_experimental_loader import load_spec_edf_scan
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        res = load_spec_edf_scan(str(tmp_path / 's.spec'), 1, str(tmp_path / 'edf'),
                                 edf_template_name='img_%05d.edf', target_size=N)
    assert len(res['warnings']) == 2 and 'WARNING' in buf.getvalue()


def test_reconstruct_orthogonalise_and_strain_sign(converted):
    import io, contextlib
    A, G, rho, r, res, out = converted
    from PyQt6.QtWidgets import QApplication
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    QApplication.instance() or QApplication([])
    from cdi_st.nn_gui_tabs import ReconstructionWorker
    got = {}
    w = ReconstructionWorker({'input_path': out, 'model_path': None, 'model_path2': None, 'mode': 'classical',
                              'n_hio': 300, 'n_raar': 300, 'n_er': 200, 'base_channels': 8, 'support_threshold': 0.05})
    w.done.connect(lambda d: got.update(d)); w.failed.connect(lambda e: got.update({'err': e}))
    with contextlib.redirect_stdout(io.StringIO()):
        w.run()
    assert 'err' not in got, got.get('err')
    assert got.get('orthogonalised')
    h = float(got['voxel_size_nm'][0])
    assert np.allclose(got['voxel_size_nm'], h)
    sup = got['support'] > 0.5
    amp = np.abs(got['object_3d'])
    vol_nm3 = (amp > 0.5 * np.percentile(amp[sup], 90)).sum() * h ** 3
    assert vol_nm3 == pytest.approx(4 / 3 * np.pi * (R_A / 10) ** 3, rel=0.1)
    from cdi_st.strain import strain_along_G
    e, ok = strain_along_G(got['object_3d'], sup, (h * 10,) * 3, got['G_vector'])
    ax = (np.arange(e.shape[0]) - e.shape[0] // 2) * h * 10
    X = np.stack(np.meshgrid(ax, ax, ax, indexing='ij'), -1)
    w_ = np.abs(got['object_3d']) * ok
    c = (X * w_[..., None]).sum((0, 1, 2)) / w_.sum()
    Xc = X - c
    rr = np.linalg.norm(Xc, axis=-1); s = Xc @ (G / np.linalg.norm(G))
    core = ok & (rr < 0.8 * R_A)
    model = EPS0 / R_A * (rr + s ** 2 / np.maximum(rr, 1e-9))
    a, b = e[core] - e[core].mean(), model[core] - model[core].mean()
    slope = (a * b).sum() / (b * b).sum()
    corr = (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())
    assert corr > 0.8
    assert slope == pytest.approx(1.0, abs=0.25)          # sign and size of the strain


def _with_header(tmp):
    # the same scan with the header lines an ID01 SPEC file carries: monochromator energy,
    # detector calibration and the first detector file; the 'nrj' motor is stale on purpose
    s = open(tmp / 's.spec').read()
    s = s.replace(f" {E_KEV}\n#N 3", " 7.0\n#N 3")
    s = s.replace("#N 3\n", f"#UMONO mono=dcm,mononrj={E_KEV:.3f}keV,monoth=8.7deg\n"
                  f"#UDETCALIB cen_pix_x={CCH[1]},cen_pix_y={CCH[0]},pixperdeg=275.6,"
                  f"det_distance_CC={D_M},det_distance_COM={D_M}\n"
                  "#ULIMA_mpx4 /data/id01/exp/edf//img_00100.edf\n#N 3\n")
    open(tmp / 'spec_h.spec', 'w').write(s)
    return str(tmp / 'spec_h.spec')


def test_header_metadata_is_used(converted, tmp_path):
    A, G, rho, r = _scan(tmp_path)
    sp = _with_header(tmp_path)
    from cdi_st.nn_experimental_loader import spec_scan_metadata, spec_edf_to_npz
    m = spec_scan_metadata(sp, 1)
    assert m['energy_keV'] == pytest.approx(E_KEV)
    assert m['cch'] == pytest.approx(CCH) and m['distance_m'] == pytest.approx(D_M)
    assert m['edf_template'] == 'img_%05d.edf' and m['detector'] == 'maxipix'
    assert os.path.samefile(m['edf_dir'], tmp_path / 'edf')
    out = str(tmp_path / 'auto.npz')
    res = spec_edf_to_npz(sp, 1, None, out, target_size=N)
    assert not res['warnings']
    z, ref = np.load(out), np.load(converted[5])
    assert np.allclose(z['A_nm'], ref['A_nm']) and np.allclose(z['q_bragg_inv_A'], ref['q_bragg_inv_A'])


def test_frame_size_comes_from_the_files(tmp_path):
    _scan(tmp_path)
    from cdi_st.nn_experimental_loader import load_spec_edf_scan
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        res = load_spec_edf_scan(str(tmp_path / 's.spec'), 1, str(tmp_path / 'edf'), edf_template_name='img_%05d.edf',
                                 target_size=N, detector_shape=(1062, 1028), detector='auto',
                                 cch=CCH, detector_distance_m=D_M, pixel_um=PIX)
    assert res['diffraction'].shape == (N, N, N) and res['diffraction'].max() > 0
