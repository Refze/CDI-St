import io
import contextlib
import numpy as np
import pytest

torch = pytest.importorskip('torch')

from cdi_st.nn_phase_model import CDI_NN, BCDIPhaseLoss, invert, wrap_pi, load_weights, output_channels


def _sample(seed=3, n=32):
    from cdi_st.nn_data_generator import generate_single_sample
    for k in range(40):
        with contextlib.redirect_stdout(io.StringIO()):
            r = generate_single_sample(seed + k, grid_size=n, rng=np.random.default_rng(seed + k), add_noise=False)
        if r is not None and np.ptp(r['phase_true'][r['support'] > 0]) > 0.5:
            return r
    raise RuntimeError("no strained sample")


def _t(a):
    return torch.from_numpy(np.ascontiguousarray(a, np.float32))[None, None]


def test_fourier_term_is_zero_at_the_true_object():
    r = _sample()
    phi = _t(r['phase_true'] / np.pi)
    S = _t(r['support'])
    amp = _t(r['amplitude'])
    out = BCDIPhaseLoss(1.0, 0.5, 0.1)(torch.cat([phi, S], 1), phi, S, amp)
    assert out['fourier'].item() < 1e-6
    assert out['phase'].item() < 1e-10 and out['density'].item() < 1e-10
    # a wrong convention is not close to zero: conjugate phase, or no centring
    bad = BCDIPhaseLoss(0, 0, 1.0)(torch.cat([-phi, S], 1), phi, S, amp)['fourier'].item()
    assert bad > 100 * out['fourier'].item() + 1e-3


def test_fourier_term_stays_zero_after_augmentation(tmp_path):
    from cdi_st.nn_dataset import BCDIDataset
    r = _sample(seed=11)
    np.savez(tmp_path / 'sample_00000.npz', amplitude=r['amplitude'], phase_true=r['phase_true'],
             support=r['support'])
    with contextlib.redirect_stdout(io.StringIO()):
        ds = BCDIDataset(str(tmp_path), augment=True)
    lf = BCDIPhaseLoss(1.0, 0.5, 0.1)
    np.random.seed(0)
    for _ in range(6):
        b = {k: (v[None] if torch.is_tensor(v) else v) for k, v in ds[0].items()}
        pred = torch.cat([b['phase_true'], b['density']], 1)
        out = lf(pred, b['phase_true'], b['support'], b['diff_amp'], density_true=b['density'])
        assert out['fourier'].item() < 1e-6


def test_dataset_passes_linear_amplitude(tmp_path):
    from cdi_st.nn_dataset import BCDIDataset
    r = _sample(seed=5)
    np.savez(tmp_path / 'sample_00000.npz', amplitude=r['amplitude'], phase_true=r['phase_true'],
             support=r['support'])
    with contextlib.redirect_stdout(io.StringIO()):
        b = BCDIDataset(str(tmp_path), augment=False)[0]
    lin = r['amplitude'] / r['amplitude'].max()
    assert np.allclose(b['diff_amp'][0].numpy(), lin, atol=1e-6)
    assert not np.allclose(b['input'][0].numpy(), lin, atol=1e-3)


def _random_case(n=24, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.arange(n) - n // 2
    X, Y, Z = torch.meshgrid(x, x, x, indexing='ij')
    S = (((X - 2) ** 2 + (Y + 1) ** 2 + Z ** 2) < 49).float()
    phi_t = 0.4 * torch.sin(X / 3.0) + 0.3 * Y / 7.0 + 0.2 * (Z > 0).float()
    pred = torch.cat([torch.rand(2, 1, n, n, n, generator=g) * 2 - 1,
                      torch.rand(2, 1, n, n, n, generator=g)], 1)
    phi_t = torch.stack([phi_t, -phi_t.flip(0)])[:, None]
    S = torch.stack([S, S])[:, None]
    amp = torch.rand(2, 1, n, n, n, generator=g)
    return pred, phi_t, S, amp


def test_loss_unchanged_by_offset_and_twin():
    lf = BCDIPhaseLoss(1.0, 0.5, 0.1)
    pred, phi_t, S, amp = _random_case()
    base = lf(pred, phi_t, S, amp)
    shifted = lf(pred, wrap_pi(phi_t + 0.37), S, amp)
    twin = lf(pred, -invert(phi_t), invert(S), amp, density_true=invert(S))
    plus2pi = lf(pred, phi_t + 2.0, S, amp)
    for o in (shifted, twin, plus2pi):
        for k in ('total', 'density', 'phase', 'fourier'):
            assert o[k].item() == pytest.approx(base[k].item(), rel=1e-5, abs=1e-7)


def test_twin_is_an_involution_and_r_to_minus_r():
    n = 8
    a = torch.arange(n ** 3, dtype=torch.float32).reshape(1, 1, n, n, n)
    assert torch.equal(invert(invert(a)), a)
    i, j, k = 3, 6, 1
    assert invert(a)[0, 0, i, j, k] == a[0, 0, (n - i) % n, (n - j) % n, (n - k) % n]


def test_twin_prediction_scores_like_the_truth():
    r = _sample(seed=21)
    phi = _t(r['phase_true'] / np.pi); S = _t(r['support']); amp = _t(r['amplitude'])
    lf = BCDIPhaseLoss(1.0, 0.5, 0.1)
    t = lf(torch.cat([-invert(phi), invert(S)], 1), phi, S, amp)
    assert t['total'].item() < 1e-5 and t['twin_fraction'].item() == 1.0


def test_gradients_reach_the_phase():
    pred, phi_t, S, amp = _random_case(seed=4)
    pred.requires_grad_(True)
    BCDIPhaseLoss(1.0, 0.5, 0.1)(pred, phi_t, S, amp)['total'].backward()
    g = pred.grad[:, 0][S[:, 0] > 0]
    assert torch.isfinite(pred.grad).all() and g.abs().mean() > 1e-6


def test_phase_only_checkpoint_still_works(tmp_path):
    torch.manual_seed(0)
    old = CDI_NN(in_channels=1, out_channels=1, base_channels=8)
    f = str(tmp_path / 'old.pt')
    torch.save({'model_state_dict': old.state_dict()}, f)
    assert output_channels(old.state_dict()) == 1
    new = CDI_NN(in_channels=1, out_channels=2, base_channels=8)
    assert load_weights(new, old.state_dict()) is False
    x = torch.rand(1, 1, 16, 16, 16)
    with torch.no_grad():
        assert torch.allclose(new(x)[:, :1], old(x), atol=1e-6)
    from cdi_st.nn_autophase_infer import supervised_nn_infer
    n = 32; q = np.arange(n) - n // 2
    X, Y, Z = np.meshgrid(q, q, q, indexing='ij')
    I = np.abs(np.fft.fftshift(np.fft.fftn(((X ** 2 + Y ** 2 + Z ** 2) < 25).astype(complex)))) ** 2
    for model in (old, new):
        torch.save({'model_state_dict': model.state_dict()}, f)
        res = supervised_nn_infer(I.astype(np.float32), f, base_channels=32)
        assert np.isfinite(res.object_3d).all() and res.phase.shape == (n, n, n)
