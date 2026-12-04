from __future__ import annotations
import os, json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from pathlib import Path
from typing import Optional, Tuple


class BCDIDataset(Dataset):

    def __init__(
        self,
        data_dir: str,
        augment: bool = False,
        normalize_phase: bool = True,
        max_samples: int = None,
        grid_size: int = None,
    ):
        self.data_dir = Path(data_dir)
        self.augment = augment
        self.normalize_phase = normalize_phase
        self.grid_size = grid_size

        # Find all .npz files
        self.files = sorted(self.data_dir.glob("sample_*.npz"))
        # Filter out metadata JSONs
        self.files = [f for f in self.files if f.suffix == '.npz']

        if max_samples is not None:
            self.files = self.files[:max_samples]

        if len(self.files) == 0:
            raise ValueError(f"No .npz files found in {data_dir}")

        print(f"BCDIDataset: {len(self.files)} samples from {data_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict:
        fpath = self.files[idx]

        data = np.load(fpath)
        amplitude = data['amplitude'].astype(np.float32)    # linear |F| = sqrt(I)
        phase = data['phase_true'].astype(np.float32)        # object phase, rad
        support = data['support'].astype(np.float32)
        density = (data['density_true'].astype(np.float32) if 'density_true' in data.files
                   else support.copy())

        if self.normalize_phase:
            phase = phase / np.pi

        if self.augment:
            amplitude, phase, support, density = _symmetry(
                [amplitude, phase, support, density], np.random.default_rng())

        # network input: log-scaled amplitude in [0, 1]; the loss gets the linear one
        log_amp = np.log10(amplitude + 1.0)
        amp_scale = float(log_amp.max())
        if amp_scale > 0:
            log_amp = log_amp / amp_scale
        if self.augment and np.random.random() < 0.3:
            log_amp = np.clip(log_amp + np.random.normal(0, np.random.uniform(0.005, 0.02),
                                                         log_amp.shape), 0, 1).astype(np.float32)
        lin = amplitude / max(float(amplitude.max()), 1e-30)

        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)[np.newaxis]).float()
        phase_tensor = t(phase)
        lin_tensor = t(lin)
        return {
            'input': t(log_amp),
            'target_phase': phase_tensor,
            'phase_true': phase_tensor,
            'support': t(support),
            'density': t(density),
            'diff_amp': lin_tensor,
            'amplitude': lin_tensor,
            'amp_scale': amp_scale,
            'file': str(fpath.name),
        }


def _reflect(a, ax):
    # r -> -r along one axis about the fftshift centre (index N//2)
    return np.roll(np.flip(a, ax), 1 - a.shape[ax] % 2, axis=ax)


def _symmetry(arrays, rng):
    # one random signed axis permutation about the fftshift centre, applied to the
    # pattern and to the real-space arrays alike: psi(Pr) has |F|(Pq), so pairs stay
    # consistent (a mirror does not change the sign of the phase)
    perm = tuple(int(i) for i in rng.permutation(3))
    flips = [ax for ax in range(3) if rng.random() < 0.5]
    out = []
    for a in arrays:
        a = np.transpose(a, perm)
        for ax in flips:
            a = _reflect(a, ax)
        out.append(np.ascontiguousarray(a))
    return out


def create_dataloaders(
    data_dir: str,
    batch_size: int = 4,
    val_fraction: float = 0.15,
    test_fraction: float = 0.05,
    num_workers: int = 4,
    max_samples: int = None,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    # Full dataset (no augmentation for splitting)
    full_ds = BCDIDataset(data_dir, augment=False, max_samples=max_samples)

    n = len(full_ds)
    n_test = max(1, int(n * test_fraction))
    n_val = max(1, int(n * val_fraction))
    n_train = n - n_val - n_test

    train_ds, val_ds, test_ds = random_split(
        full_ds,
        [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(seed),
    )

    # Wrap train split with augmentation
    train_ds.dataset = BCDIDataset(data_dir, augment=True, max_samples=max_samples)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    print(f"  Train: {n_train}  Val: {n_val}  Test: {n_test}")
    print(f"  Batch size: {batch_size}")

    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    # Quick test
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else './training_data'
    ds = BCDIDataset(data_dir, augment=True)
    print(f"Dataset size: {len(ds)}")

    sample = ds[0]
    print(f"Input shape:   {sample['input'].shape}")
    print(f"Phase shape:   {sample['target_phase'].shape}")
    print(f"Support shape: {sample['support'].shape}")
    print(f"Input range:   [{sample['input'].min():.3f}, {sample['input'].max():.3f}]")
    print(f"Phase range:   [{sample['target_phase'].min():.3f}, {sample['target_phase'].max():.3f}]")
    print(f"Support sum:   {sample['support'].sum():.0f} voxels")
