import json
import os

import numpy as np
import pytest

from cdi_st.bcdi_core import (BCDIConfig, CrystalBuilder, ReflectionCalculator, BCDISimulator,
                              DislocationConfig, export_measurement, lattice_html_with_controls)


def _sim(N=96, OS=4., cells=12, shape='cube', strain='none'):
    c = BCDIConfig('Al')
    c.SUPERCELL_MULT = (cells,) * 3
    c.SIM_GRID_MAX = N
    c.TARGET_OVERSAMPLING = OS
    c.PARTICLE_SHAPE = shape
    c.STRAIN_TYPE = strain
    c.STRAIN_MAGNITUDE = 2e-3
    b = CrystalBuilder(c)
    b.build()
    r = ReflectionCalculator(c, b).select_reflection((1, 1, 1))
    s = BCDISimulator(c, r, b)
    s.simulate()
    return c, r, s


def _gui():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PyQt6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    import cdi_st.nn_gui_tabs as T
    return T


@pytest.fixture(scope='module')
def sphere():
    return _sim(shape='sphere', strain='radial_gradient')


@pytest.mark.parametrize('ext', ['.npz', '.h5'])
def test_export_crops_q_and_carries_truth(sphere, tmp_path, ext):
    c, r, s = sphere
    f = str(tmp_path / ('m' + ext))
    export_measurement(s, r, c, f, size=32)
    from cdi_st.nn_autophase_infer import load_input
    I, truth, vox = load_input(f)
    k = 96 // 2 - 16
    assert I.shape == (32,) * 3
    assert np.allclose(I, s.diff_volume[k:k + 32, k:k + 32, k:k + 32])
    assert truth is not None and truth['phase_true'].shape == (32,) * 3
    assert np.array_equal(truth['support'] > 0.5, s._sup(32, 4.))
    assert np.allclose(vox, c.particle_size_angstrom * 4. / 32 / 10)
    T = _gui()
    g = T._read_geometry(f)
    assert g['OS'] == pytest.approx(4.) and np.allclose(g['G'], r['G_vector'])


def test_full_export_resampled_like_cropped_export(sphere, tmp_path):
    c, r, s = sphere
    full, small = str(tmp_path / 'f.npz'), str(tmp_path / 's.npz')
    export_measurement(s, r, c, full, size=None)
    export_measurement(s, r, c, small, size=32)
    T = _gui()
    zf, zs = np.load(full), np.load(small)
    a, n1 = T._q_resample(zf['diffraction_volume'], 32, 1.0)
    assert np.allclose(a, zs['diffraction_volume'])
    assert np.allclose(T._truth_resample(zf['support'], n1, 32), zs['support'])
    assert np.allclose(T._truth_resample(zf['phase_true'], n1, 32), zs['phase_true'], atol=1e-5)
    assert np.allclose(zf['voxel_size_nm'] * n1 / 32, zs['voxel_size_nm'])


def test_oversampling_estimate(sphere):
    T = _gui()
    c, r, s = _sim(N=96, OS=5.)
    assert np.allclose(T._estimate_os(s.diff_volume), 5., rtol=0.1)


def test_align_to_truth_undoes_twin_and_shift(sphere):
    T = _gui()
    c, r, s = sphere
    sup = s._sup(64, 4.).astype(np.float32)
    ph = s._displacement(64, c.particle_size_angstrom, 4.) * sup
    ph = ph + 1.5 * sup * (np.linspace(-1, 1, 64) ** 2 * 8)[:, None, None]
    o = sup * np.exp(1j * ph)
    tw = np.roll(np.conj(np.flip(o)), (1, 1, 1), axis=(0, 1, 2))
    tw = np.roll(tw, (3, -2, 1), axis=(0, 1, 2)) * np.exp(0.7j)
    got, sp, twin, shift = T._align_to_truth(tw, np.abs(tw) > 0.5, ph, sup)
    assert twin and shift == (-3, 2, -1)
    m = sup > 0.5
    d = np.angle(got[m] * np.exp(-1j * ph[m]))
    assert np.ptp(np.angle(np.exp(1j * (d - d.mean())))) < 1e-4


def test_checkpoint_grid_from_sidecar_and_name(tmp_path):
    torch = pytest.importorskip('torch')
    from cdi_st.nn_autophase_infer import checkpoint_grid
    p = tmp_path / 'net.pt'
    torch.save({'model_state_dict': {}}, p)
    assert checkpoint_grid(p) is None
    (tmp_path / 'net_config.json').write_text(json.dumps({'grid_size': 48}))
    assert checkpoint_grid(p) == 48
    q = tmp_path / 'AutoPhaseNet3D_N64_v1.pt'
    torch.save({'model_state_dict': {}}, q)
    assert checkpoint_grid(q) == 64
    torch.save({'grid_size': 32}, q)
    assert checkpoint_grid(q) == 32


def test_local_strain_peaks_at_dislocation_core():
    c = BCDIConfig('Al')
    c.SUPERCELL_MULT = (10, 10, 10)
    c.DISLOCATION = DislocationConfig('edge')
    b = CrystalBuilder(c)
    b.build()
    assert b.local_strain() is None
    b.apply_dislocation_displacement()
    e = b.local_strain()
    p = b._ideal
    ctr = (p.max(0) + p.min(0)) / 2
    r = np.linalg.norm((p - ctr)[:, :2], axis=1)
    inner = (p[:, 2] > p[:, 2].min() + 5) & (p[:, 2] < p[:, 2].max() - 5)
    assert e[inner & (r < 4)].mean() > 5 * e[inner & (r > 10) & (r < 14)].mean()
    html = lattice_html_with_controls(b, 50000, 3, show_dislocation=True)
    assert 'Dislocation line' in html and 'updCut' in html and '\u2014' not in html
    d = b._defects[0]
    assert d['kind'] == 'line' and np.isclose(np.linalg.norm(d['xi']), 1)


def test_bandlimited_truth_reproduces_the_exported_data(sphere, tmp_path):
    c, r, s = sphere
    f = str(tmp_path / 'b.npz')
    export_measurement(s, r, c, f, size=32)
    z = np.load(f)
    b = z['object_bandlimited'].astype(np.float64)
    F = np.abs(np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(b[0] + 1j * b[1]))))
    from cdi_st.recon import rfac
    assert rfac(F, np.sqrt(z['diffraction_volume'])) < 5e-3


def test_strain_ignores_low_amplitude_rim():
    from cdi_st.strain import strain_along_G, particle_mask
    n = 32
    x = np.arange(n) - n // 2
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
    inner = (np.abs(X) <= 5) & (np.abs(Y) <= 5) & (np.abs(Z) <= 5)
    rim = (np.abs(X) <= 8) & (np.abs(Y) <= 8) & (np.abs(Z) <= 8)
    rng = np.random.default_rng(0)
    psi = np.where(inner, 1.0, 0.05 * rim * np.exp(2j * np.pi * rng.random(X.shape)))
    assert np.array_equal(particle_mask(psi, rim), inner)
    e, ok = strain_along_G(psi, rim, (2., 2., 2.), (1., 1., 1.))
    assert ok.sum() > 0 and np.abs(e[ok]).max() < 1e-6


def test_retrieval_reports_r_of_support_constrained_estimate():
    from cdi_st.nn_phase_retrieval import run_phase_retrieval
    n = 32
    x = np.arange(n) - n // 2
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
    obj = ((np.abs(X) <= 4) & (np.abs(Y) <= 4) & (np.abs(Z) <= 4)).astype(complex)
    A = np.abs(np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(obj)))).astype(np.float32)
    sup = ((np.abs(X) <= 6) & (np.abs(Y) <= 6) & (np.abs(Z) <= 6)).astype(np.float32)
    r = run_phase_retrieval(A, support=sup, n_hio=60, n_raar=0, n_er=40, use_shrink_wrap=True,
                            shrink_wrap_interval=10, shrink_wrap_sigma=(2.0, 1.0), shrink_wrap_threshold=0.2)
    assert len(r.error_metric) == 101 and r.error_metric[-1] < 0.05
