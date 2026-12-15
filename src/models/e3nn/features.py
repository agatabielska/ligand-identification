"""First, parameter-free stage of ConfigurableSpectralModel: its output feeds SpectralNet.

Input:  a batch of B point clouds, (B, N, 4), each point (x, y, z, density)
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
    """Compute spherical-harmonic coefficients relative to the density-weighted centre.

    Returns:
        One table per cloud (shell-channel rows, harmonic columns),
        shape (B, K*C, (lmax+1)^2).
    """
    coords, density = x[..., :3], x[..., 3]
    density = density.clamp_min(0)
    valid = (density > 0).to(density.dtype)
    channels = torch.stack([density, valid, density * density], dim=-1)[..., :n_channels]
    channels = channels / channels.sum(1, keepdim=True).clamp(min=1e-8)

    density_weighted_centre = (coords * channels[..., :1]).sum(1, keepdim=True)
    relative_coords = coords - density_weighted_centre
    radius = relative_coords.norm(dim=-1)

    harmonics = spherical_harmonics(
        list(range(lmax + 1)), relative_coords, normalize=True, normalization="integral"
    )
    gauss_weights = torch.exp(-(((radius[..., None] - centers) / width) ** 2))
    weighted_channels = (gauss_weights[..., :, None] * channels[..., None, :]).flatten(2)
    return torch.einsum("bnj,bnm->bjm", weighted_channels, harmonics)