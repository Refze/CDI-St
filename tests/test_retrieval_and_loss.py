import numpy as np
import pytest

from cdi_st.nn_phase_retrieval import _r_factor, run_phase_retrieval


def test_r_factor_is_scale_invariant():
    m = np.random.default_rng(0).random((8, 8, 8)) + 0.1
    assert _r_factor(m, 2.0 * m) < 1e-12


def test_final_r_never_worse_than_best_er_iterate():
    n = 16
    x = np.arange(n) - n // 2
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
    sup = ((np.abs(X) <= 3) & (np.abs(Y) <= 3) & (np.abs(Z) <= 2)).astype(np.float32)
    obj = sup * np.exp(0.3j * X / 3.0)
    A = np.abs(np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(obj)))).astype(np.float32)
    phase0 = np.random.default_rng(7).uniform(-np.pi, np.pi, (n, n, n)).astype(np.float32)
    big = ((np.abs(X) <= 5) & (np.abs(Y) <= 5) & (np.abs(Z) <= 4)).astype(np.float32)
    n_hio, n_raar, n_er = 20, 20, 15
    r = run_phase_retrieval(A, initial_phase=phase0, support=big, n_hio=n_hio, n_raar=n_raar,
                            n_er=n_er, algorithm='hybrid', use_shrink_wrap=False)
    err = r.error_metric
    assert len(err) == n_hio + n_raar + n_er + 1
    er_stage = err[n_hio + n_raar:n_hio + n_raar + n_er]
    assert err[-1] <= min(er_stage) + 1e-12
    F = np.abs(np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(r.object_3d))))
    assert _r_factor(A, F) == pytest.approx(err[-1], abs=1e-12)
    assert np.allclose(r.amplitude, np.abs(r.object_3d)) and np.allclose(r.phase, np.angle(r.object_3d))


def test_phase_smoothness_respects_wrap():
    torch = pytest.importorskip('torch')
    from cdi_st.nn_autophase_model import UnsupervisedBCDILoss
    phase = torch.zeros((1, 1, 2, 2, 2))
    phase[:, :, 0] = 0.99
    phase[:, :, 1] = -0.99
    sup = torch.ones_like(phase)
    mag = torch.ones_like(phase)
    tv = float(UnsupervisedBCDILoss(tv_phase=1.0)(mag, mag, mag, phase, sup)['tv_phase'])
    assert tv == pytest.approx(0.02 ** 2 / 3.0, rel=1e-3)
    assert tv < 1e-3 * 1.98 ** 2 / 3.0


def test_classical_final_r_never_worse_than_er_stage():
    from cdi_st import recon
    n = 32
    x = np.arange(n) - n // 2
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
    obj = ((np.abs(X) <= 4) & (np.abs(Y) <= 4) & (np.abs(Z) <= 3)) * np.exp(0.4j * X / 4.0)
    I = np.abs(np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(obj)))) ** 2
    I = np.random.default_rng(3).poisson(I / I.max() * 1e4).astype(float)
    rho, sup, errs = recon.retrieve(I, recipe='HIO:40,RAAR:40,ER:20', sw_every=20, seed=1)
    assert errs[-1] <= min(errs[80:100]) + 1e-12
    assert recon.rfactor(recon._F(rho), np.sqrt(I)) == pytest.approx(errs[-1], abs=1e-12)
