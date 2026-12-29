"""Parameter-free spherical-harmonic transform for the spectral encoder.

Input:  a batch of B point clouds, (B, N, 4), each point (x, y, z, intensity)
Output: spherical-harmonic coefficients, (B, K*C, (lmax+1)^2),
        for K radial shells and C channels
"""
import torch
from e3nn.o3 import spherical_harmonics


def sh_coefficients(x, lmax, n_shells, r_max, n_channels, chunk):
    """Compute the coefficients, at most `chunk` point clouds at a time."""
    centers = torch.linspace(0, r_max, n_shells, device=x.device)
    width = r_max / n_shells
    outs = []
    for xc in x.split(chunk):
        outs.append(_extract_sh_features(xc, lmax, centers, width, n_channels))
    return torch.cat(outs)


def _extract_sh_features(x, lmax, centers, width, n_channels):
    """Compute spherical-harmonic coefficients relative to the intensity-weighted centre.

    Returns:
        One table per cloud (shell-channel rows, harmonic columns),
        shape (B, K*C, (lmax+1)^2).
    """
    coords, intensity = x[..., :3], x[..., 3]
    intensity = intensity.clamp_min(0)
    valid = (intensity > 0).to(intensity.dtype)
    channels = torch.stack([intensity, valid, intensity * intensity], dim=-1)[..., :n_channels]
    channels = channels / channels.sum(1, keepdim=True).clamp(min=1e-8)

    intensity_weighted_centre = (coords * channels[..., :1]).sum(1, keepdim=True)
    relative_coords = coords - intensity_weighted_centre
    radius = relative_coords.norm(dim=-1)

    harmonics = spherical_harmonics(
        list(range(lmax + 1)), relative_coords, normalize=True, normalization="integral"
    )
    gauss_weights = torch.exp(-(((radius[..., None] - centers) / width) ** 2))
    weighted_channels = (gauss_weights[..., :, None] * channels[..., None, :]).flatten(2)
    return torch.einsum("bnj,bnm->bjm", weighted_channels, harmonics)