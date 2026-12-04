from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock3D(nn.Module):

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class DownBlock(nn.Module):
    """Downsample by 2x using strided convolution, then double conv block."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.down = nn.Conv3d(in_ch, in_ch, kernel_size=2, stride=2, bias=False)
        self.conv = ConvBlock3D(in_ch, out_ch)

    def forward(self, x):
        return self.conv(self.down(x))


class UpBlock(nn.Module):

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.conv = ConvBlock3D(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        # Upsample to match skip connection size
        x = F.interpolate(x, size=skip.shape[2:], mode='trilinear', align_corners=False)
        # Concatenate along channel dimension
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class CDI_NN(nn.Module):
    # channel 0: phase in units of pi (tanh); channel 1, when out_channels = 2: density
    # in [0, 1] (sigmoid). Checkpoints from before 0.4.0 have the phase channel only.

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 2,
        base_channels: int = 32,
    ):
        super().__init__()
        C = base_channels
        self.out_channels = out_channels

        # Encoder
        self.enc1 = ConvBlock3D(in_channels, C)       # → C
        self.enc2 = DownBlock(C, C * 2)                # → 2C
        self.enc3 = DownBlock(C * 2, C * 4)            # → 4C

        # Bottleneck
        self.bottleneck = DownBlock(C * 4, C * 8)      # → 8C

        # Decoder (with skip connections)
        self.dec3 = UpBlock(C * 8, C * 4, C * 4)       # 8C + 4C → 4C
        self.dec2 = UpBlock(C * 4, C * 2, C * 2)       # 4C + 2C → 2C
        self.dec1 = UpBlock(C * 2, C, C)                # 2C + C  → C

        # Output head
        self.out_conv = nn.Sequential(
            nn.Conv3d(C, C // 2, kernel_size=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv3d(C // 2, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # Encoder
        s1 = self.enc1(x)             # [B, C,  N,   N,   N]
        s2 = self.enc2(s1)            # [B, 2C, N/2, N/2, N/2]
        s3 = self.enc3(s2)            # [B, 4C, N/4, N/4, N/4]

        # Bottleneck
        b = self.bottleneck(s3)       # [B, 8C, N/8, N/8, N/8]

        # Decoder with skip connections
        d3 = self.dec3(b, s3)         # [B, 4C, N/4, N/4, N/4]
        d2 = self.dec2(d3, s2)        # [B, 2C, N/2, N/2, N/2]
        d1 = self.dec1(d2, s1)        # [B, C,  N,   N,   N]

        h = self.out_conv(d1)
        if self.out_channels == 1:
            return torch.tanh(h)
        return torch.cat([torch.tanh(h[:, :1]), torch.sigmoid(h[:, 1:2])], dim=1)


def output_channels(state_dict) -> int:
    w = state_dict.get('out_conv.2.weight')
    return int(w.shape[0]) if w is not None else 1


def load_weights(model, state_dict) -> bool:
    # True if the checkpoint fits exactly. A phase-only checkpoint (before 0.4.0)
    # loaded into a phase + density model keeps its phase head; density starts fresh.
    try:
        model.load_state_dict(state_dict)
        return True
    except RuntimeError:
        own = model.state_dict()
        for k, v in state_dict.items():
            if k not in own: continue
            if own[k].shape == v.shape:
                own[k].copy_(v)
            elif k.startswith('out_conv.2.') and v.shape[1:] == own[k].shape[1:]:
                n = min(v.shape[0], own[k].shape[0])
                own[k][:n].copy_(v[:n])
            else:
                raise
        return False


# ═══════════════════════════════════════════════════════════════════════════════
# Loss functions
# ═══════════════════════════════════════════════════════════════════════════════

_AX = (-3, -2, -1)


def wrap_pi(x):
    # phase difference in units of pi, wrapped to (-1, 1]
    return torch.atan2(torch.sin(torch.pi * x), torch.cos(torch.pi * x)) / torch.pi


def invert(x):
    # r -> -r about the fftshift centre (index N//2): flip, then roll by 1 on even axes
    x = torch.flip(x, dims=_AX)
    return torch.roll(x, shifts=tuple(1 - n % 2 for n in x.shape[-3:]), dims=_AX)


def fourier_amplitude(psi):
    # same centring and sign as the data generator: |fftshift(fftn(ifftshift(psi)))|
    return torch.abs(torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(psi, dim=_AX), dim=_AX), dim=_AX))


class BCDIPhaseLoss(nn.Module):
    # L = alpha <(rho_hat - rho)^2>  (mean over the grid)
    #   + beta  <wrap(phi_hat - phi - c)^2>_S   (phi in units of pi, c the circular mean)
    #   + gamma | |F[psi_hat]|/|F[psi_hat]|_2 - |F_meas|/|F_meas|_2 |^2,  psi_hat = rho_hat e^(i pi phi_hat)
    # Each sample keeps the smaller density + phase loss of its target and of the twin
    # (rho(-r), -phi(-r), S(-r)); |F| is the same for both, so the Fourier term is not affected.

    def __init__(self, alpha: float = 1.0, beta: float = 0.5, gamma: float = 0.1,
                 alpha_amp: float = None, beta_phase: float = None, gamma_diff: float = None):
        super().__init__()
        self.alpha = alpha_amp if alpha_amp is not None else alpha
        self.beta = beta_phase if beta_phase is not None else beta
        self.gamma = gamma_diff if gamma_diff is not None else gamma

    def forward(self, pred=None, phase_true=None, support=None, amplitude=None,
                density_true=None, phase_pred=None, diff_amp=None) -> dict:
        pred = phase_pred if pred is None else pred
        amplitude = diff_amp if amplitude is None else amplitude
        with torch.autocast(device_type=pred.device.type, enabled=False):
            phi = pred[:, 0].float()
            rho_hat = pred[:, 1].float() if pred.shape[1] > 1 else None
            S = support[:, 0].float()
            rho = S if density_true is None else density_true[:, 0].float()
            phi_t = phase_true[:, 0].float()

            terms = []
            for pt, st, rt in ((phi_t, S, rho), (-invert(phi_t), invert(S), invert(rho))):
                d = wrap_pi(phi - pt)
                c = torch.atan2((st * torch.sin(torch.pi * d)).sum(_AX),
                                (st * torch.cos(torch.pi * d)).sum(_AX)) / torch.pi
                d = wrap_pi(d - c[:, None, None, None])
                lp = (st * d ** 2).sum(_AX) / st.sum(_AX).clamp(min=1.0)
                lr = (((rho_hat - rt) ** 2).mean(_AX) if rho_hat is not None else torch.zeros_like(lp))
                terms.append((self.alpha * lr + self.beta * lp, lr, lp))
            twin = terms[1][0] < terms[0][0]
            l_rho = torch.where(twin, terms[1][1], terms[0][1])
            l_phi = torch.where(twin, terms[1][2], terms[0][2])

            l_f = torch.zeros_like(l_phi)
            if amplitude is not None and self.gamma > 0:
                dens = rho_hat if rho_hat is not None else S
                a = fourier_amplitude(dens * torch.exp(1j * torch.pi * phi))
                m = amplitude[:, 0].float()
                a = a / a.pow(2).sum(_AX, keepdim=True).sqrt().clamp(min=1e-12)
                m = m / m.pow(2).sum(_AX, keepdim=True).sqrt().clamp(min=1e-12)
                l_f = ((a - m) ** 2).sum(_AX)

            total = (self.alpha * l_rho + self.beta * l_phi + self.gamma * l_f).mean()
        return {'total': total, 'density': l_rho.mean(), 'phase': l_phi.mean(),
                'fourier': l_f.mean(), 'twin_fraction': twin.float().mean()}


# ═══════════════════════════════════════════════════════════════════════════════
# Utilities
# ═══════════════════════════════════════════════════════════════════════════════

def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_summary(model: nn.Module, grid_size: int = 64):
    """Print model architecture summary."""
    n_params = count_parameters(model)
    print(f"\n{'='*50}")
    print(f"CDI_NN Summary")
    print(f"{'='*50}")
    print(f"  Parameters:     {n_params:,}")
    print(f"  Grid size:      {grid_size}³")

    # Estimate memory
    param_mb = n_params * 4 / 1e6  # float32
    # Activation memory (rough: ~4x input per level, 4 levels)
    act_mb = 4 * grid_size**3 * 4 * (1 + 2 + 4 + 8) / 1e6
    print(f"  Param memory:   {param_mb:.1f} MB")
    print(f"  Act. memory:    ~{act_mb:.0f} MB (per sample)")
    print(f"  Recommended:    batch_size=8 for ≥8GB GPU")
    print(f"{'='*50}\n")


if __name__ == '__main__':
    model = CDI_NN(in_channels=1, base_channels=32)
    model_summary(model, grid_size=64)
    x = torch.randn(2, 1, 64, 64, 64)
    with torch.no_grad():
        y = model(x)
    print(f"Input:  {x.shape}")
    print(f"Output: {y.shape}  phase [{y[:, 0].min():.2f}, {y[:, 0].max():.2f}]  density [{y[:, 1].min():.2f}, {y[:, 1].max():.2f}]")
    loss_fn = BCDIPhaseLoss()
    phase_true = torch.rand(2, 1, 64, 64, 64) * 2 - 1
    support = (torch.rand(2, 1, 64, 64, 64) > 0.9).float()
    amplitude = torch.rand(2, 1, 64, 64, 64)
    for k, v in loss_fn(y, phase_true, support, amplitude).items():
        print(f"  {k}: {v.item():.4f}")
