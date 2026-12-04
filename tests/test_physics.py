import numpy as np
import pytest

from cdi_st import defects as D
from cdi_st.bcdi_core import (BCDIConfig, CrystalBuilder, ReflectionCalculator, BCDISimulator,
                              DislocationConfig, DislocationLoopConfig, add_experimental_noise)

S = D.PHASE_SIGN


def _sim(mat='Pt', hkl=(1, 1, 1), N=48, strain='none', eps=1e-3, dc=None, dl=None, shape='cube', cells=12):
    c = BCDIConfig(mat)
    c.SUPERCELL_MULT = (cells,) * 3
    c.SIM_GRID_MAX = N
    c.PARTICLE_SHAPE = shape
    c.STRAIN_TYPE = strain
    c.STRAIN_MAGNITUDE = eps
    c.DISLOCATION = dc
    c.DISLOCATION_LOOP = dl
    b = CrystalBuilder(c)
    b.build()
    rc = ReflectionCalculator(c, b)
    r = rc.select_reflection(hkl)
    return c, r, BCDISimulator(c, r, b)


def _ring(cfg, b, xi, G, radius=6.0, n=720):
    # phase winding (in turns) around a dislocation through the origin, counter-clockwise about xi
    x_, y_, z_, _, _ = D.dislocation_frame(b, xi)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    P = radius * (np.cos(t)[:, None] * x_ + np.sin(t)[:, None] * y_)
    u = D.dislocation_displacement(P[:, 0], P[:, 1], P[:, 2], b, xi, np.zeros(3), 0.3)
    phi = S * (G[0] * u[0] + G[1] * u[1] + G[2] * u[2])
    d = np.angle(np.exp(1j * np.diff(np.append(phi, phi[0]))))
    return d.sum() / (2 * np.pi), phi


# --- lattice translations -----------------------------------------------------------

@pytest.mark.parametrize("mat,length,count", [
    ('Pt', 3.924 / np.sqrt(2), 12),
    ('W', 3.165 * np.sqrt(3) / 2, 8),
    ('GaN', 3.189, 6),
])
def test_lattice_translations(mat, length, count):
    cart, frac, L = D.lattice_translations(BCDIConfig(mat))
    s = D.shells(L)[0]
    assert L[s][0] == pytest.approx(length, rel=1e-6)
    assert s.stop - s.start == count


# --- dislocations -------------------------------------------------------------------

def test_screw_invisible_when_g_dot_b_is_zero():
    cfg = BCDIConfig('Pt')
    b = np.array([0.5, -0.5, 0.0]) * cfg.LATTICE_A
    G = D.g_vector(cfg, (1, 1, 1))
    assert abs(G @ b) < 1e-12
    w, phi = _ring(cfg, b, b, G)
    assert np.abs(phi).max() < 1e-12


@pytest.mark.parametrize("hkl,turns", [((0, 0, 2), 2), ((1, 1, 1), 1), ((2, 0, 0), 0)])
def test_screw_winding_equals_g_dot_b(hkl, turns):
    cfg = BCDIConfig('Pt')
    b = np.array([0, 0, 1.0]) * cfg.LATTICE_A
    G = D.g_vector(cfg, hkl)
    assert G @ b / (2 * np.pi) == pytest.approx(turns)
    w, _ = _ring(cfg, b, b, G)
    assert w == pytest.approx(S * turns, abs=1e-9)


def test_edge_residual_contrast_with_g_dot_b_zero():
    cfg = BCDIConfig('Pt')
    b = np.array([0.5, 0.5, 0.0]) * cfg.LATTICE_A
    xi = np.array([1.0, -1.0, 0.0])
    G = D.g_vector(cfg, (0, 0, 2))
    assert abs(G @ b) < 1e-12
    w, phi = _ring(cfg, b, xi, G)
    assert w == pytest.approx(0.0, abs=1e-9)          # single-valued
    assert np.ptp(phi) > 0.1                          # but not zero: the u_y term


@pytest.mark.parametrize("line", ['Z', 'Y'])
def test_legacy_edge_matches_old_formula(line):
    c, r, sim = _sim(hkl=(2, 0, 0), N=48, dc=DislocationConfig(dtype='edge', line_dir=line, nu=0.3))
    tA = c.particle_size_angstrom
    ph = sim._displacement(48, tA, c.TARGET_OVERSAMPLING)
    ext = tA * c.TARGET_OVERSAMPLING
    X, Y, Z = np.meshgrid(*[sim._axis(48, ext[i]) for i in range(3)], indexing='ij')
    b, nu = c.LATTICE_A, 0.3
    DX, DY = (X, Y) if line == 'Z' else (X, Z)
    R2 = DX ** 2 + DY ** 2
    old = np.linalg.norm(r['G_vector']) * (b / (2 * np.pi)) * (np.arctan2(DY, DX) + DX * DY / (2 * (1 - nu) * R2))
    far = R2 > (4 * b) ** 2
    d = np.angle(np.exp(1j * (ph - S * old)))[far]   # documented sign: phi = -G.u
    assert np.abs(d).max() < 1e-4


def test_simulate_mixed_crystallographic_dislocation_is_finite():
    cfg = BCDIConfig('Pt')
    dc = DislocationConfig(b_vec=np.array([0.5, 0.5, 0]) * cfg.LATTICE_A, line_vec=[1, 0, 1], nu=0.38)
    c, r, sim = _sim(hkl=(1, 1, 1), N=48, dc=dc, shape='sphere')
    d, _ = sim.simulate()
    assert np.isfinite(d).all() and d.max() > 0


def test_atom_positions_move_by_the_full_vector_u():
    cfg = BCDIConfig('Pt')
    cfg.SUPERCELL_MULT = (8, 8, 8)
    cfg.DISLOCATION = DislocationConfig(dtype='edge', line_dir='Z')
    b = CrystalBuilder(cfg); b.build()
    p0 = b.supercell_positions_ang.copy()
    b.apply_dislocation_displacement()
    du = b.supercell_positions_ang - p0
    assert np.abs(du[:, 1]).max() > 1e-3              # u_y present, not only u_x
    assert np.abs(du[:, 2]).max() < 1e-12             # pure edge: nothing along the line


# --- loop ---------------------------------------------------------------------------

def _poly_solid_angle(P, c, n, R, M=3000):
    n = n / np.linalg.norm(n)
    a = np.cross(n, [1, 0, 0] if abs(n[0]) < 0.9 else [0, 1, 0]); a /= np.linalg.norm(a)
    bb = np.cross(n, a)
    t = np.linspace(0, 2 * np.pi, M, endpoint=False)
    V = c + R * (np.cos(t)[:, None] * a + np.sin(t)[:, None] * bb)
    om = np.zeros(len(P))
    for i in range(M):
        A, B, C = c - P, V[i] - P, V[(i + 1) % M] - P
        la, lb, lc = (np.linalg.norm(x, axis=1) for x in (A, B, C))
        num = np.einsum('ij,ij->i', A, np.cross(B, C))
        den = la * lb * lc + np.einsum('ij,ij->i', A, B) * lc + np.einsum('ij,ij->i', A, C) * lb + np.einsum('ij,ij->i', B, C) * la
        om += 2 * np.arctan2(num, den)
    return -om


def test_loop_solid_angle_exact():
    rng = np.random.default_rng(0)
    c, n, R = np.array([1., -2, .5]), np.array([1., 2, 3]), 20.
    P = c + rng.uniform(-60, 60, (300, 3))
    a = D.loop_solid_angle(P[:, 0], P[:, 1], P[:, 2], c, n, R)
    p = _poly_solid_angle(P, c, n, R)
    assert np.abs(a - p).max() < 1e-4
    nn = n / np.linalg.norm(n)
    up = D.loop_solid_angle(*(c + 1e-6 * nn), c, n, R)
    dn = D.loop_solid_angle(*(c - 1e-6 * nn), c, n, R)
    assert up - dn == pytest.approx(4 * np.pi, abs=1e-4)


def test_loop_phase_uses_g_dot_n():
    c, r, sim = _sim(hkl=(2, 0, 0), N=40, dl=DislocationLoopConfig(radius_angstrom=10, normal='Z'))
    ph = sim._displacement(40, c.particle_size_angstrom, c.TARGET_OVERSAMPLING)
    assert np.abs(ph).max() < 1e-9                    # G.n = 0: no solid-angle contrast


# --- analytical strain models ---------------------------------------------------------

def test_radial_model_is_odd_and_zero_on_plane_normal_to_G():
    c, r, sim = _sim(hkl=(0, 0, 2), N=48, strain='radial_gradient', eps=1e-3)
    ph = sim._displacement(48, c.particle_size_angstrom, c.TARGET_OVERSAMPLING)
    inner = ph[1:, 1:, 1:]                            # index i <-> N - i about N//2
    assert np.allclose(inner, -inner[::-1, ::-1, ::-1], atol=1e-6)
    assert np.abs(ph[:, :, 24]).max() < 1e-7          # plane z = 0, normal to G = (002)
    X = sim._axis(48, (c.particle_size_angstrom * c.TARGET_OVERSAMPLING)[2])
    Rp = 0.5 * float(np.mean(c.particle_size_angstrom))
    G = np.linalg.norm(r['G_vector'])
    assert ph[24, 24, 30] == pytest.approx(S * 1e-3 * (abs(X[30]) / Rp) * G * X[30], rel=1e-4)


def test_screw_strain_type_and_alias():
    for st in ('screw_dislocation', 'edge_dislocation'):
        c, r, sim = _sim(hkl=(0, 0, 2), N=32, strain=st)
        ph = sim._displacement(32, c.particle_size_angstrom, c.TARGET_OVERSAMPLING)
        k = 6
        path = ([(16 + k, 16 + j) for j in range(-k, k)] + [(16 - j, 16 + k) for j in range(-k, k)]
                + [(16 - k, 16 - j) for j in range(-k, k)] + [(16 + j, 16 - k) for j in range(-k, k)])
        ring = np.array([ph[i, j, 16] for i, j in path])
        w = np.angle(np.exp(1j * (np.roll(ring, -1) - ring))).sum() / (2 * np.pi)
        assert w == pytest.approx(S * 2, abs=1e-6)    # b = a along z, G = (002)


def test_random_strain_depends_on_seed():
    c, r, sim = _sim(hkl=(1, 1, 1), N=24, strain='random')
    c.STRAIN_SEED = 1
    a = sim._displacement(24, c.particle_size_angstrom, c.TARGET_OVERSAMPLING)
    c.STRAIN_SEED = 2
    b = sim._displacement(24, c.particle_size_angstrom, c.TARGET_OVERSAMPLING)
    assert np.abs(a - b).max() > 1e-6


# --- reflections ----------------------------------------------------------------------

def test_select_reflection_returns_requested_hkl():
    c, r, _ = _sim(hkl=(0, 0, 2))
    assert tuple(r['hkl']) == (0, 0, 2)
    assert np.allclose(r['G_vector'], [0, 0, 4 * np.pi / c.LATTICE_A])
    rep = tuple(r['hkl_rep'])
    assert sorted(map(abs, rep)) == [0, 0, 2]
    c2, r2, _ = _sim(hkl=rep)
    assert r2['F_squared'] == pytest.approx(r['F_squared'], rel=1e-9)
    assert r2['d_hkl'] == pytest.approx(r['d_hkl'])


def test_export_keeps_requested_hkl(tmp_path):
    from cdi_st.bcdi_core import export_measurement
    c, r, sim = _sim(hkl=(0, 0, 2), N=24)
    sim.simulate()
    f = str(tmp_path / 'm.npz')
    export_measurement(sim, r, c, f)
    z = np.load(f)
    assert tuple(z['hkl']) == (0, 0, 2) and np.allclose(z['G_vector'], r['G_vector'])


# --- sampling geometry ----------------------------------------------------------------

def test_voxel_size_for_diagonal_B():
    from cdi_st import geometry as geo
    dq = np.array([1e-3, 2e-3, 1.5e-3]); N = (64, 48, 80)
    A = geo.real_space_steps(np.diag(dq), N)
    assert np.allclose(geo.voxel_size_nm(A), 2 * np.pi / (np.array(N) * dq) / 10)


def test_voxel_size_unchanged_after_zoom():
    from cdi_st import geometry as geo
    from scipy.ndimage import zoom
    B = np.array([[1e-3, 2e-4, 0], [0, 1.2e-3, 3e-4], [1e-4, 0, 9e-4]])
    f = 64 / 96
    assert np.allclose(geo.real_space_steps(B / f, (64,) * 3), geo.real_space_steps(B, (96,) * 3))
    # numerically: the Patterson function keeps its size in voxels when the pattern is zoomed
    n = 96; x = np.arange(n) - n // 2
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
    obj = ((X ** 2 + Y ** 2 + Z ** 2) <= 6 ** 2).astype(float)
    I = np.abs(np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(obj)))) ** 2
    Iz = zoom(I, f, order=1, grid_mode=True, mode='grid-constant')

    def radius(I_):
        P = np.abs(np.fft.fftshift(np.fft.ifftn(np.fft.ifftshift(I_))))
        c = P.shape[0] // 2
        prof = P[c:, c, c] / P[c, c, c]
        return int(np.argmax(prof < 0.05))
    assert abs(radius(Iz) - radius(I)) <= 1


def test_id01_sampling_matrix_magnitudes():
    pytest.importorskip('xrayutilities')
    from cdi_st import geometry as geo
    E = 9000.0; k = 2 * np.pi / (12398.42 / E)
    eta = 16.0 + 0.004 * np.arange(-5, 6); n = len(eta)
    q = geo.q_arrays('ID01', E, [eta, np.zeros(n)], [np.zeros(n), np.full(n, 32.0)],
                     (258, 258), (516, 516), distance_m=1.2, pixel_um=55)
    B = geo.sampling_matrix(q, (5, 258, 258))
    qn = np.linalg.norm(q[5, 258, 258])
    assert qn == pytest.approx(2 * k * np.sin(np.radians(16.0)), rel=1e-3)
    assert np.linalg.norm(B[:, 0]) == pytest.approx(qn * np.radians(0.004), rel=2e-2)
    assert np.linalg.norm(B[:, 1]) == pytest.approx(k * 55e-6 / 1.2, rel=2e-2)
    assert np.linalg.norm(B[:, 2]) == pytest.approx(k * 55e-6 / 1.2, rel=2e-2)


def test_unsupported_geometry_message():
    from cdi_st import geometry as geo
    with pytest.raises(ValueError, match='Unsupported diffractometer'):
        geo.preset('SIXS')


# --- orthogonalisation and strain -----------------------------------------------------

def test_orthogonalisation_round_trip():
    from cdi_st.ortho import orthogonalise_object
    A = 2.0 * np.array([[1.0, 0.45, 0.2], [0.0, 1.0, 0.3], [0.1, 0.0, 1.0]])
    n = 64; c = n // 2; R = 18.0
    m = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing='ij'), -1) - c
    r = m @ A.T
    obj = (np.linalg.norm(r, axis=-1) < R).astype(np.complex64)
    o, sup, h, mid = orthogonalise_object(obj, A)
    assert h == pytest.approx(np.linalg.norm(A, axis=0).min())
    ax = (np.arange(o.shape[0]) - o.shape[0] // 2) * h
    X = np.stack(np.meshgrid(ax + mid[0], ax + mid[1], ax + mid[2], indexing='ij'), -1)
    truth = np.linalg.norm(X, axis=-1) < R
    got = np.abs(o) > 0.5
    dice = 2 * (got & truth).sum() / (got.sum() + truth.sum())
    assert dice >= 0.95


def test_strain_from_linear_ramp():
    from cdi_st.strain import strain_along_G
    G = np.array([1.2, -0.7, 2.1]); Gh = G / np.linalg.norm(G); eps0 = 3e-4
    h = (2.5, 3.0, 2.0)                                # A per voxel
    n = 40
    X, Y, Z = np.meshgrid(*[(np.arange(n) - n // 2) * h[i] for i in range(3)], indexing='ij')
    s = Gh[0] * X + Gh[1] * Y + Gh[2] * Z
    u_G = eps0 * s                                     # u = eps0 * s * G_hat
    psi = np.exp(1j * S * np.linalg.norm(G) * u_G)
    sup = np.ones(psi.shape, bool)
    eps, ok = strain_along_G(psi, sup, h, G)
    assert np.abs(eps[ok] / eps0 - 1).max() < 0.01


def test_strain_sign_survives_twin():
    from cdi_st.strain import strain_along_G
    G = np.array([0, 0, 2.0]); n = 32
    z = (np.arange(n) - n // 2) * 2.0
    u = 5e-4 * (z ** 2) / 20.0                         # compressive below, tensile above
    psi = np.broadcast_to(np.exp(1j * S * G[2] * u), (n, n, n)).copy()
    sup = np.ones(psi.shape, bool)
    e1, ok = strain_along_G(psi, sup, (2.0,) * 3, G)
    twin = np.conj(psi[::-1, ::-1, ::-1])
    e2, _ = strain_along_G(twin, sup, (2.0,) * 3, G)
    assert np.allclose(e1[ok], e2[::-1, ::-1, ::-1][ok], atol=1e-7)


# --- detector, exports, training data -------------------------------------------------

def test_dead_time_paralysable():
    from cdi_st.ortho import apply_dead_time
    c = np.array([0.0, 1e3, 1e5, 1e6])
    out = apply_dead_time(c, 100e-9, 1.0)
    assert np.allclose(out, c * np.exp(-c * 100e-9))
    assert np.array_equal(apply_dead_time(c, 0, 1.0), c)
    v = np.zeros((8, 8, 8)); v[4, 4, 4] = 1.0; v[0, 0, 0] = 1e-6
    a = add_experimental_noise(v, n_photons=1e7, photon_mode='peak', poisson=False, dead_time_s=1e-7, exposure_s=1.0)
    assert a.max() == pytest.approx(1e7 * np.exp(-1.0), rel=1e-5)


def test_cxi_round_trip(tmp_path):
    h5py = pytest.importorskip('h5py')
    from cdi_st.cxi import write_cxi, read_cxi
    rng = np.random.default_rng(0)
    obj = (rng.random((8, 9, 10)) + 1j * rng.random((8, 9, 10))).astype(np.complex64)
    f = str(tmp_path / 'o.cxi')
    write_cxi(f, obj, obj.real > .5, voxel_size_nm=[5, 6, 7], G=[0, 0, 3.2])
    d = read_cxi(f)
    assert np.allclose(d['object'], obj) and np.allclose(d['voxel_size_nm'], [5, 6, 7])
    with h5py.File(f, 'r') as h:
        assert h['entry_1/data_1/data'].shape == obj.shape
        assert h['entry_1/image_1/data_space'][()].decode() == 'real'


def test_generator_metadata_and_fractions():
    from cdi_st.nn_data_generator import generate_single_sample, class_fractions, random_strain
    import io, contextlib
    rng = np.random.default_rng(0)
    assert all(random_strain(rng)[0] != 'edge_dislocation' for _ in range(200))
    found = False
    for i in range(30):
        r = generate_single_sample(i, grid_size=24, rng=np.random.default_rng(500 + i), add_noise=False)
        if r and r['metadata']['has_dislocation']:
            m = r['metadata']
            assert m['g_dot_b_over_2pi'] == pytest.approx(round(m['g_dot_b_over_2pi']), abs=1e-6)
            assert len(m['burgers_vector_A']) == 3 and len(m['line_direction']) == 3
            found = True
            break
    assert found
    with contextlib.redirect_stdout(io.StringIO()):
        f = class_fractions(100, seed=1)
    assert 0 < f['dislocated'] < 1 and abs(sum(f['combinations'].values()) - 1) < 1e-9


def test_checkpoint_loads_at_trained_width(tmp_path):
    torch = pytest.importorskip('torch')
    from cdi_st.nn_autophase_model import AutoPhaseNet3D
    from cdi_st.nn_autophase_infer import checkpoint_channels, nn_only_infer
    f = str(tmp_path / 'm.pt')
    torch.manual_seed(0)
    torch.save({'model_state_dict': AutoPhaseNet3D(base_channels=8).state_dict()}, f)   # no width stored
    assert checkpoint_channels(f) == 8
    n = 32; x = np.arange(n) - n // 2
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
    I = np.abs(np.fft.fftn(((X ** 2 + Y ** 2 + Z ** 2) < 25).astype(complex))) ** 2
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        r = nn_only_infer(np.fft.fftshift(I).astype(np.float32), f, base_channels=32, support_method='blob')
    assert np.isfinite(r.object_3d).all()
