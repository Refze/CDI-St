from __future__ import annotations
import os, sys, json, argparse, time
import numpy as np
from pathlib import Path
from typing import Optional

from .bcdi_core import (
    MATERIAL_PRESETS, BCDIConfig, CrystalBuilder, ReflectionCalculator,
    BCDISimulator, DislocationConfig, add_experimental_noise,
    default_shape_for_material, compatible_shapes
)
from . import defects


def random_material(rng: np.random.Generator) -> str:
    names = list(MATERIAL_PRESETS.keys())
    return rng.choice(names)


def random_shape(material_name: str, rng: np.random.Generator) -> str:
    shapes = compatible_shapes(material_name)
    return rng.choice(shapes)


def random_supercell(rng: np.random.Generator, min_n: int = 10, max_n: int = 30) -> tuple:
    nx = rng.integers(min_n, max_n + 1)
    ny = rng.integers(min_n, max_n + 1)
    nz = rng.integers(min_n, max_n + 1)
    return (int(nx), int(ny), int(nz))


def random_strain(rng: np.random.Generator) -> tuple:
    # dislocations come only from random_dislocation
    strain_types = ['none', 'none', 'radial_gradient', 'random']
    # Weight 'none' more heavily for balanced training
    stype = rng.choice(strain_types)
    if stype == 'none':
        return stype, 0.0
    mag = float(10 ** rng.uniform(-5, -3))  # 1e-5 to 1e-3
    return stype, mag


def random_dislocation(rng: np.random.Generator, cfg, p_none: float = 0.6) -> Optional[DislocationConfig]:
    if isinstance(cfg, (int, float, np.floating)):
        return _random_dislocation_axis(rng, float(cfg), p_none)
    if rng.random() < p_none:
        return None
    cart, frac, L = defects.lattice_translations(cfg)
    sh = defects.shells(L)
    first = cart[sh[0]]
    b = first[rng.integers(0, len(first))]
    bh = b / np.linalg.norm(b)
    t2 = None
    # t2 neither parallel nor perpendicular to b, so (b, t2) is the close-packed slip
    # plane: {111} in fcc, {110} in bcc, basal in hexagonal cells
    for s_ in sh[:4]:
        c = cart[s_]
        cos = np.abs(c @ bh) / np.linalg.norm(c, axis=1)
        ok = (cos < 1 - 1e-6) & (cos > 1e-6)
        if ok.any():
            c = c[ok]; t2 = c[rng.integers(0, len(c))]; break
    dtype = str(rng.choice(['edge', 'screw', 'mixed']))
    if t2 is None:
        dtype = 'screw'
    if dtype == 'screw': xi = bh
    elif dtype == 'edge': xi = np.cross(b, np.cross(b, t2))
    else: xi = t2
    xi = xi / np.linalg.norm(xi)
    px = float(rng.uniform(0.3, 0.7))
    py = float(rng.uniform(0.3, 0.7))
    nu = float(rng.uniform(0.2, 0.4))
    return DislocationConfig(dtype=dtype, pos_frac=(px, py), b_vec=b, line_vec=xi, nu=nu)


def _random_dislocation_axis(rng, lattice_a, p_none=0.6):
    if rng.random() < p_none:
        return None
    dtype = rng.choice(['edge', 'screw', 'mixed'])
    px = float(rng.uniform(0.3, 0.7))
    py = float(rng.uniform(0.3, 0.7))
    line_dir = rng.choice(['X', 'Y', 'Z'])
    b = float(lattice_a * rng.uniform(0.8, 1.2))
    nu = float(rng.uniform(0.2, 0.4))
    return DislocationConfig(
        dtype=dtype, pos_frac=(px, py), line_dir=line_dir,
        b_angstrom=b, nu=nu
    )


def dislocation_metadata(disloc, cfg, hkl) -> dict:
    if disloc is None:
        return {}
    b, xi = defects.dislocation_vectors(disloc, cfg)
    bf = np.linalg.solve(cfg.lattice_vectors_cartesian.T, b)
    G = defects.g_vector(cfg, hkl)
    return {
        'burgers_vector_A': [float(x) for x in b],
        'burgers_vector_frac': [round(float(x), 6) for x in bf],
        'line_direction': [float(x) for x in xi],
        'g_dot_b_over_2pi': round(float(G @ b) / (2 * np.pi), 6),
        'g_dot_b_cross_xi': round(float(G @ np.cross(b, xi)), 6),
    }


def random_reflection(reflections_df, rng: np.random.Generator):
    if len(reflections_df) == 0:
        return None
    # Prefer BCDI-flagged reflections
    bcdi = reflections_df[reflections_df['BCDI_flag']]
    if len(bcdi) > 0 and rng.random() < 0.8:
        row = bcdi.iloc[rng.integers(0, len(bcdi))]
    else:
        row = reflections_df.iloc[rng.integers(0, len(reflections_df))]
    return row['hkl']


def draw_config(rng, grid_size=64, fixed_material=None, randomize_dislocation=True,
                randomize_strain=True) -> BCDIConfig:
    material = fixed_material if fixed_material else random_material(rng)
    cfg = BCDIConfig(material)
    cfg.PARTICLE_SHAPE = random_shape(material, rng)
    cfg.SUPERCELL_MULT = random_supercell(rng)
    # the FFT grid is SIM_GRID_MAX (DETECTOR_N_PIXELS returns it); NX/NY are only
    # the panel size, so setting them alone left every sample at 192^3
    cfg.DETECTOR_NX = grid_size
    cfg.DETECTOR_NY = grid_size
    cfg.SIM_GRID_MAX = grid_size
    strain_type, strain_mag = random_strain(rng)
    if not randomize_strain:
        strain_type, strain_mag = 'none', 0.0
    cfg.STRAIN_TYPE = strain_type
    cfg.STRAIN_MAGNITUDE = strain_mag
    cfg.STRAIN_SEED = int(rng.integers(0, 2**31 - 1))
    cfg.DISLOCATION = random_dislocation(rng, cfg) if randomize_dislocation else None
    cfg.TARGET_OVERSAMPLING = float(rng.uniform(3.0, 7.0))
    return cfg


def generate_single_sample(
    sample_id: int,
    grid_size: int = 64,
    rng: np.random.Generator = None,
    add_noise: bool = True,
    fixed_material: str = None,
    randomize_dislocation: bool = True,
    randomize_strain: bool = True,
) -> dict:
    if rng is None:
        rng = np.random.default_rng(sample_id)

    cfg = draw_config(rng, grid_size, fixed_material, randomize_dislocation, randomize_strain)
    material, shape = cfg.MATERIAL_NAME, cfg.PARTICLE_SHAPE
    strain_type, strain_mag, disloc = cfg.STRAIN_TYPE, cfg.STRAIN_MAGNITUDE, cfg.DISLOCATION

    # ── 2. Build crystal ──────────────────────────────────────────────────
    builder = CrystalBuilder(cfg)
    builder.build()
    builder.apply_shape_filter()
    if cfg.DISLOCATION:
        builder.apply_dislocation_displacement()

    # ── 3. Calculate reflections and pick one ──────────────────────────────
    rc = ReflectionCalculator(cfg, builder)
    df = rc.calculate()
    if len(df) == 0:
        return None  # Skip if no valid reflections

    hkl = random_reflection(df, rng)
    if hkl is None:
        return None
    refl = rc.select_reflection(hkl)

    # ── 4. Run forward simulation ─────────────────────────────────────────
    sim = BCDISimulator(cfg, refl, builder)
    sim.simulate()

    if sim.diff_volume is None:
        return None

    # ── 5. Extract the ground-truth phase and support ─────────────────────
    N = grid_size
    tA = cfg.particle_size_angstrom
    OS = cfg.TARGET_OVERSAMPLING

    # Reconstruct the support mask (same logic as simulator)
    support = sim._sup(N, OS).astype(np.float32)

    # Reconstruct the phase field (same logic as simulator)
    phase_true = sim._displacement(N, tA, OS)

    # The diffraction pattern
    diffraction = sim.diff_volume.copy()

    # Optionally add noise
    noisy = False
    if add_noise and rng.random() < 0.3:
        noise_opts = {}
        if rng.random() < 0.7:
            noise_opts['poisson'] = True
        if rng.random() < 0.3:
            noise_opts['readout_noise'] = float(rng.uniform(1, 10))
        if rng.random() < 0.2:
            noise_opts['air_scatter'] = float(rng.uniform(10, 200))
        if noise_opts:
            diffraction = add_experimental_noise(diffraction, **noise_opts,
                                                  seed=sample_id)
            noisy = True

    # Amplitude = sqrt(intensity)
    amplitude = np.sqrt(np.maximum(diffraction, 0)).astype(np.float32)

    # ── 6. Build metadata ─────────────────────────────────────────────────
    metadata = {
        'sample_id': sample_id,
        'material': material,
        'shape': shape,
        'supercell': list(cfg.SUPERCELL_MULT),
        'grid_size': grid_size,
        'strain_type': strain_type,
        'strain_magnitude': float(strain_mag),
        'has_dislocation': disloc is not None,
        'dislocation_type': disloc.dtype if disloc else 'none',
        **dislocation_metadata(disloc, cfg, hkl),
        'hkl': [int(x) for x in hkl],
        'oversampling': float(cfg.TARGET_OVERSAMPLING),
        'noisy': noisy,
        'particle_size_nm': cfg.particle_size_nm.tolist(),
    }

    return {
        'G_vector': np.asarray(refl['G_vector'], np.float32),
        'amplitude': amplitude,
        'phase_true': phase_true,
        'support': support,
        'diffraction': diffraction.astype(np.float32),
        'metadata': metadata,
    }


def generate_dataset(
    output_dir: str,
    num_samples: int = 2000,
    grid_size: int = 64,
    seed: int = 42,
    fixed_material: str = None,
    add_noise: bool = True,
    resume: bool = True,
    randomize_dislocation: bool = True,
    randomize_strain: bool = True,
):

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    manifest = []
    generated = 0
    skipped = 0
    failed = 0
    t0 = time.time()

    print(f"{'='*60}")
    print(f"BCDI Training Data Generator")
    print(f"{'='*60}")
    print(f"  Output:     {out.resolve()}")
    print(f"  Samples:    {num_samples}")
    print(f"  Grid size:  {grid_size}³")
    print(f"  Material:   {fixed_material or 'random (all presets)'}")
    print(f"  Noise:      {'yes (30% of samples)' if add_noise else 'no'}")
    print(f"  Seed:       {seed}")
    print(f"{'='*60}\n")

    for i in range(num_samples):
        fname = f"sample_{i:05d}.npz"
        fpath = out / fname

        # Resume support
        if resume and fpath.exists():
            skipped += 1
            continue

        rng = np.random.default_rng(seed + i)

        try:
            result = generate_single_sample(
                sample_id=i,
                grid_size=grid_size,
                rng=rng,
                add_noise=add_noise,
                fixed_material=fixed_material,
                randomize_dislocation=randomize_dislocation,
                randomize_strain=randomize_strain,
            )

            if result is None:
                failed += 1
                continue

            # Save compressed
            # Real-space voxel pitch (nm): needed by reconstruction GUI
            # voxel pitch = (object size × oversampling) / grid_size
            psize_arr = np.asarray(result['metadata']['particle_size_nm'], dtype=np.float32)
            voxel_size_nm = (psize_arr * float(result['metadata']['oversampling'])
                              / float(grid_size))
            np.savez_compressed(
                fpath,
                amplitude=result['amplitude'],
                phase_true=result['phase_true'],
                support=result['support'],
                diffraction=result['diffraction'],
                voxel_size_nm=voxel_size_nm,
                particle_size_nm=psize_arr,
                G_vector=result['G_vector'],
            )

            # Save metadata separately for fast loading
            meta_path = out / f"sample_{i:05d}_meta.json"
            with open(meta_path, 'w') as f:
                json.dump(result['metadata'], f, indent=2)

            manifest.append(result['metadata'])
            generated += 1

            # Progress
            elapsed = time.time() - t0
            rate = generated / max(elapsed, 1)
            eta = (num_samples - i - 1) / max(rate, 0.01)

            if (generated % 10 == 0) or generated == 1:
                m = result['metadata']
                print(
                    f"  [{generated:4d}/{num_samples}] "
                    f"{m['material']:12s} {m['shape']:10s} "
                    f"hkl={m['hkl']}  strain={m['strain_type']:16s} "
                    f"disl={'Y' if m['has_dislocation'] else 'N'}  "
                    f"noise={'Y' if m['noisy'] else 'N'}  "
                    f"({rate:.1f} samp/s, ETA {eta/60:.0f}min)"
                )

        except Exception as e:
            failed += 1
            if failed < 20:
                print(f"  [FAIL] Sample {i}: {e}")

    # Save manifest
    manifest_path = out / "manifest.json"
    with open(manifest_path, 'w') as f:
        json.dump({
            'num_samples': generated,
            'grid_size': grid_size,
            'seed': seed,
            'samples': manifest
        }, f, indent=2)

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"  Generated: {generated}")
    print(f"  Skipped:   {skipped}")
    print(f"  Failed:    {failed}")
    print(f"  Time:      {elapsed:.1f}s ({elapsed/60:.1f}min)")
    print(f"  Manifest:  {manifest_path}")
    print(f"{'='*60}")



def class_fractions(n: int = 2000, seed: int = 42, grid_size: int = 64,
                    fixed_material: str = None, verbose: bool = True) -> dict:
    # draws the configurations exactly as generate_dataset does, without simulating
    dfs = {}
    counts = {'unstrained': 0, 'radial_gradient': 0, 'random': 0, 'dislocated': 0,
              'dislocated_gb0': 0, 'dislocated_invisible': 0,
              'edge': 0, 'screw': 0, 'mixed': 0}
    combos = {}
    for i in range(n):
        rng = np.random.default_rng(seed + i)
        cfg = draw_config(rng, grid_size, fixed_material)
        m = cfg.MATERIAL_NAME
        if m not in dfs:
            c = BCDIConfig(m); c.SUPERCELL_MULT = (1, 1, 1)
            b = CrystalBuilder(c); b.build()
            dfs[m] = ReflectionCalculator(c, b).calculate()
        hkl = random_reflection(dfs[m], rng)
        d = cfg.DISLOCATION
        key = (cfg.STRAIN_TYPE, d is not None)
        combos[key] = combos.get(key, 0) + 1
        if cfg.STRAIN_TYPE == 'none' and d is None: counts['unstrained'] += 1
        if cfg.STRAIN_TYPE in ('radial_gradient', 'random'): counts[cfg.STRAIN_TYPE] += 1
        if d is not None:
            counts['dislocated'] += 1; counts[d.dtype] += 1
            md = dislocation_metadata(d, cfg, hkl)
            if abs(md['g_dot_b_over_2pi']) < 1e-6:
                counts['dislocated_gb0'] += 1
                if abs(md['g_dot_b_cross_xi']) < 1e-6: counts['dislocated_invisible'] += 1
    out = {k: v / n for k, v in counts.items() if not k.startswith('dislocated_') and k not in ('edge', 'screw', 'mixed')}
    nd = max(counts['dislocated'], 1)
    out['gb0_among_dislocated'] = counts['dislocated_gb0'] / nd
    out['invisible_among_dislocated'] = counts['dislocated_invisible'] / nd
    for t in ('edge', 'screw', 'mixed'): out[f'{t}_among_dislocated'] = counts[t] / nd
    out['combinations'] = {f'{k[0]}{" + dislocation" if k[1] else ""}': v / n for k, v in sorted(combos.items())}
    if verbose:
        print(f"Class fractions from {n} configurations (seed {seed}, no simulation):")
        for k in ('unstrained', 'radial_gradient', 'random', 'dislocated'):
            print(f"  {k:26s} {100 * out[k]:6.2f} %")
        print(f"  of the dislocated: g.b = 0 {100 * out['gb0_among_dislocated']:.2f} %, "
              f"also g.(b x xi) = 0 {100 * out['invisible_among_dislocated']:.2f} %; "
              + ", ".join(f"{t} {100 * out[t + '_among_dislocated']:.1f} %" for t in ('edge', 'screw', 'mixed')))
        for k, v in out['combinations'].items():
            print(f"  {k:26s} {100 * v:6.2f} %")
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Generate BCDI training data for NN phase retrieval'
    )
    parser.add_argument('--output_dir', type=str, default='./training_data',
                        help='Output directory for .npz files')
    parser.add_argument('--num_samples', type=int, default=2000,
                        help='Number of samples to generate')
    parser.add_argument('--grid_size', type=int, default=64,
                        help='Grid size N (volume is NxNxN)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--material', type=str, default=None,
                        help='Lock to a specific material (e.g., "Au")')
    parser.add_argument('--no_noise', action='store_true',
                        help='Disable noise augmentation')
    parser.add_argument('--no_resume', action='store_true',
                        help='Regenerate all samples from scratch')
    parser.add_argument('--no_dislocations', action='store_true',
                        help='Disable random dislocations (all samples are clean)')
    parser.add_argument('--no_strain', action='store_true',
                        help='Disable random strain (all samples are unstrained)')
    parser.add_argument('--class_fractions', action='store_true',
                        help='Print the class fractions of num_samples configurations and exit')
    args = parser.parse_args()
    if args.class_fractions:
        class_fractions(args.num_samples, args.seed, args.grid_size, args.material)
        sys.exit(0)

    generate_dataset(
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        grid_size=args.grid_size,
        seed=args.seed,
        fixed_material=args.material,
        add_noise=not args.no_noise,
        resume=not args.no_resume,
        randomize_dislocation=not args.no_dislocations,
        randomize_strain=not args.no_strain,
    )
