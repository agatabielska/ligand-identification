"""SO(3)-invariant 3D structural descriptors for Cryo-EM ligand point clouds.

Designed as lightweight, parameter-free GPU branches that complement SpectralNet's
Gaussian-shell features inside the ensemble head:
  1. ``compute_zernike_descriptors``: 3D Zernike moment norms F_{nl} (orthogonal
     polynomials on the unit ball, standard in structural biology / BioZernike)
     across density and occupancy channels.
  2. ``compute_shape_descriptors``: Gyration-tensor shape invariants (asphericity,
     acylindricity, relative shape anisotropy kappa^2, eigenvalue ratios), radial
     quantiles, density distribution moments, and a 16-bin weighted pairwise
     distance histogram (molecular RDF / D2 signature).
"""

from __future__ import annotations

import math
from functools import lru_cache

import torch
import torch.nn.functional as F
from e3nn.o3 import spherical_harmonics


@lru_cache(maxsize=16)
def zernike_nl_pairs(max_order: int) -> tuple[tuple[int, int], ...]:
    """Return all valid 3D Zernike (n, l) pairs with 0 <= l <= n <= max_order, (n-l) even."""
    pairs = []
    for n in range(max_order + 1):
        for l in range(n % 2, n + 1, 2):
            pairs.append((n, l))
    return tuple(pairs)


def zernike_descriptor_dim(max_order: int, n_channels: int = 2) -> int:
    return len(zernike_nl_pairs(max_order)) * n_channels


@lru_cache(maxsize=16)
def _zernike_radial_coeffs(max_order: int) -> tuple[tuple[tuple[int, float], ...], ...]:
    """Exact polynomial coefficients for 3D Zernike radial functions R_{nl}(r).

    Uses the 3D Zernike radial polynomial:
      Q_{kl}(r) = sum_{nu=0}^k (-1)^{k-nu} * sqrt((2l + 4k + 3) / 3)
                  * binom(2k, k) * ... (orthonormal on [0, 1] with weight r^2 dr).
    Specifically, we use the standard Canterakis (1999) orthonormal 3D radial
    polynomials R_{nl}(r) with k = (n - l) // 2.
    """
    specs = []
    for n, l in zernike_nl_pairs(max_order):
        k = (n - l) // 2
        # Canterakis (1999) coefficients q_{kl}^{nu}:
        # R_{nl}(r) = sum_{nu=0}^k q_{kl}^{nu} * r^{2*nu + l}
        # where q_{kl}^{nu} = ((-1)^k / 2^(2k)) * sqrt((2l + 4k + 3) / 3)
        #   * binom(2k, k) * (-1)^nu * (binom(k, nu) * binom(2(k+l+nu)+1, 2k)) / binom(k+l+nu, k)
        norm_factor = math.sqrt((2 * l + 4 * k + 3) / 3.0)
        base = ((-1.0) ** k) / (4.0 ** k) * norm_factor * math.comb(2 * k, k)
        terms = []
        for nu in range(k + 1):
            power = 2 * nu + l
            coeff = (
                base
                * ((-1.0) ** nu)
                * math.comb(k, nu)
                * math.comb(2 * (k + l + nu) + 1, 2 * k)
                / math.comb(k + l + nu, k)
            )
            terms.append((power, float(coeff)))
        specs.append(tuple(terms))
    return tuple(specs)


def _trim_padding(x: torch.Tensor) -> torch.Tensor:
    n_pts = x.shape[1]
    pos = torch.arange(1, n_pts + 1, device=x.device)
    n = int(((x[..., 3] > 0) * pos).max().item())
    return x[:, : max(n, 1)]


@torch.no_grad()
def compute_zernike_descriptors(
    x: torch.Tensor,
    max_order: int = 6,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Compute SO(3)-invariant 3D Zernike descriptors F_{nl} for a batch of point clouds.

    Args:
        x: Tensor of shape ``(B, N, 4)`` with ``(x, y, z, density)``.
        max_order: Maximum Zernike order ``N_max`` (e.g. 4, 6, or 8).
        chunk_size: Chunk size along batch axis to bound temporary memory.

    Returns:
        Tensor of shape ``(B, 2 * num_pairs)`` (density and occupancy channels,
        log1p-stabilized).
    """
    pairs = zernike_nl_pairs(max_order)
    coeff_specs = _zernike_radial_coeffs(max_order)
    degrees = list(range(max_order + 1))

    outs = []
    with torch.autocast(device_type=x.device.type, enabled=False):
        x_f = x.float()
        for xc in x_f.split(chunk_size):
            xc = _trim_padding(xc)
            coords = xc[..., :3]
            density = xc[..., 3].clamp_min(0.0)
            valid = (density > 0).to(density.dtype)

            w_dens = density / density.sum(dim=1, keepdim=True).clamp_min(1e-8)
            w_occ = valid / valid.sum(dim=1, keepdim=True).clamp_min(1e-8)
            channels = torch.stack([w_dens, w_occ], dim=-1)  # (B, N, 2)

            # Center on density-weighted centroid and map into the unit ball r <= 1.
            center = (coords * w_dens.unsqueeze(-1)).sum(dim=1, keepdim=True)
            rel = coords - center
            r = rel.norm(dim=-1)  # (B, N)
            r_max = (r * valid).amax(dim=1, keepdim=True).clamp_min(1e-6)
            r_unit = (r / r_max).clamp(0.0, 1.0)

            # Spherical harmonics Y_l^m(rel) for all degrees 0..max_order: (B, N, (N_max+1)^2)
            sh = spherical_harmonics(
                degrees, rel, normalize=True, normalization="integral"
            )

            # Precompute powers r_unit^p for p = 0..max_order once.
            r_pows = [torch.ones_like(r_unit)]
            for _ in range(max_order):
                r_pows.append(r_pows[-1] * r_unit)

            # Evaluate orthonormal radial basis R_{nl}(r): (B, N, P)
            radial_list = []
            for terms in coeff_specs:
                rad = torch.zeros_like(r_unit)
                for power, coeff in terms:
                    rad = rad + coeff * r_pows[power]
                radial_list.append(rad)
            radial = torch.stack(radial_list, dim=-1)  # (B, N, P)

            # Compute rotation-invariant norms F_{nl} = ||Omega_{nl}||_2 per (n, l) & channel.
            desc_parts = []
            for p_idx, (_, l) in enumerate(pairs):
                sh_l = sh[..., l * l : (l + 1) ** 2]  # (B, N, 2l+1)
                w_rad = radial[..., p_idx : p_idx + 1] * channels  # (B, N, 2)
                omega = torch.einsum("bnc,bnm->bcm", w_rad, sh_l)  # (B, 2, 2l+1)
                norm = omega.square().sum(dim=-1).clamp_min(1e-12).sqrt()  # (B, 2)
                desc_parts.append(torch.log1p(norm))
            outs.append(torch.cat(desc_parts, dim=-1))  # (B, 2*P)
    return torch.cat(outs, dim=0)


SHAPE_DESCRIPTOR_DIM = 36  # 20 gyration/radial/density + 16 RDF histogram bins


@torch.no_grad()
def compute_shape_descriptors(
    x: torch.Tensor,
    n_rdf_bins: int = 16,
    rdf_top_k: int = 128,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Compute 36 SO(3)-invariant molecular shape, density, and RDF descriptors.

    All outputs are strictly invariant to 3D rotations and translations.
    """
    outs = []
    with torch.autocast(device_type=x.device.type, enabled=False):
        x_f = x.float()
        for xc in x_f.split(chunk_size):
            xc = _trim_padding(xc)
            bsz, n_pts, _ = xc.shape
            coords = xc[..., :3]
            density = xc[..., 3].clamp_min(0.0)
            valid = density > 0
            valid_f = valid.to(density.dtype)

            total_d = density.sum(dim=1).clamp_min(1e-8)
            w = density / total_d.unsqueeze(-1)  # (B, N)
            center = (coords * w.unsqueeze(-1)).sum(dim=1, keepdim=True)
            rel = coords - center
            r = rel.norm(dim=-1) * valid_f  # (B, N)
            r_max = r.amax(dim=1).clamp_min(1e-6)
            r_unit = (r / r_max.unsqueeze(-1)).clamp(0.0, 1.0)

            # 1. Gyration tensor eigenvalues & shape invariants (9 features)
            cov = torch.einsum("bn,bni,bnj->bij", w, rel, rel)
            eye = torch.eye(3, device=xc.device, dtype=xc.dtype).unsqueeze(0)
            eigvals = torch.linalg.eigvalsh(cov + 1e-8 * eye).clamp_min(1e-8)  # asc: l3 <= l2 <= l1
            l3, l2, l1 = eigvals[:, 0], eigvals[:, 1], eigvals[:, 2]
            trace = (l1 + l2 + l3).clamp_min(1e-8)
            asphericity = (l1 - 0.5 * (l2 + l3)) / trace
            acylindricity = (l2 - l3) / trace
            anisotropy = (
                1.0 - 3.0 * (l1 * l2 + l2 * l3 + l3 * l1) / (trace * trace)
            ).clamp(0.0, 1.0)
            ratio_21 = l2 / l1
            ratio_31 = l3 / l1
            ratio_32 = l3 / l2
            gyration_feats = torch.stack(
                [
                    l1.sqrt(),
                    l2.sqrt(),
                    l3.sqrt(),
                    asphericity,
                    acylindricity,
                    anisotropy,
                    ratio_21,
                    ratio_31,
                    ratio_32,
                ],
                dim=-1,
            )  # (B, 9)

            # 2. Radial density profile moments & quantiles (6 features)
            r_mean = (w * r_unit).sum(dim=1)
            r_var = (w * (r_unit - r_mean.unsqueeze(-1)).square()).sum(dim=1).clamp_min(1e-8)
            r_std = r_var.sqrt()
            r_skew = (
                w * ((r_unit - r_mean.unsqueeze(-1)) / r_std.unsqueeze(-1)) ** 3
            ).sum(dim=1).clamp(-5.0, 5.0)
            # Weighted CDF quantiles at 25%, 50%, 75%
            r_sorted, sort_idx = torch.sort(r_unit, dim=1)
            w_sorted = w.gather(1, sort_idx)
            cdf = torch.cumsum(w_sorted, dim=1)
            q25_idx = (cdf >= 0.25).to(torch.int64).argmax(dim=1, keepdim=True)
            q50_idx = (cdf >= 0.50).to(torch.int64).argmax(dim=1, keepdim=True)
            q75_idx = (cdf >= 0.75).to(torch.int64).argmax(dim=1, keepdim=True)
            r_q25 = r_sorted.gather(1, q25_idx).squeeze(1)
            r_q50 = r_sorted.gather(1, q50_idx).squeeze(1)
            r_q75 = r_sorted.gather(1, q75_idx).squeeze(1)
            radial_feats = torch.stack(
                [r_mean, r_std, r_skew, r_q25, r_q50, r_q75], dim=-1
            )  # (B, 6)

            # 3. Density distribution concentration & entropy (5 features)
            n_valid = valid_f.sum(dim=1).clamp_min(1.0)
            d_mean = total_d / n_valid
            d_max = density.amax(dim=1).clamp_min(1e-8)
            d_peak_ratio = torch.log1p(d_max / d_mean.clamp_min(1e-8))
            d_var = (
                valid_f * (density - d_mean.unsqueeze(-1)).square()
            ).sum(dim=1) / n_valid
            d_cv = d_var.clamp_min(1e-12).sqrt() / d_mean.clamp_min(1e-8)
            d_entropy = -(w * w.clamp_min(1e-12).log()).sum(dim=1) / torch.log(
                n_valid.clamp_min(2.0)
            )
            d_log_sum = torch.log1p(total_d)
            d_log_max = torch.log1p(d_max)
            density_feats = torch.stack(
                [d_log_sum, d_log_max, d_peak_ratio, torch.log1p(d_cv), d_entropy],
                dim=-1,
            )  # (B, 5)

            # 4. Pairwise distance histogram (molecular RDF / D2 signature, 16 bins)
            k = min(rdf_top_k, n_pts)
            top_vals, top_idx = torch.topk(density, k=k, dim=1, largest=True, sorted=True)
            top_coords = rel.gather(1, top_idx.unsqueeze(-1).expand(-1, -1, 3))
            top_coords_unit = top_coords / r_max.view(bsz, 1, 1)
            dists = torch.cdist(top_coords_unit, top_coords_unit)  # (B, k, k) in [0, 2]
            top_w = top_vals / top_vals.sum(dim=1, keepdim=True).clamp_min(1e-8)
            pair_w = top_w.unsqueeze(2) * top_w.unsqueeze(1)  # (B, k, k)
            # Zero out diagonal (self-distances)
            diag_mask = 1.0 - torch.eye(k, device=xc.device, dtype=xc.dtype).unsqueeze(0)
            pair_w = pair_w * diag_mask
            pair_w = pair_w / pair_w.sum(dim=(1, 2), keepdim=True).clamp_min(1e-8)

            # Soft Gaussian binning over [0, 2.0] for smooth, exact GPU computation.
            centers = torch.linspace(0.05, 1.95, n_rdf_bins, device=xc.device, dtype=xc.dtype)
            sigma = 2.0 / n_rdf_bins
            # (B, k*k, 1) vs (1, 1, bins)
            d_flat = dists.reshape(bsz, -1, 1)
            w_flat = pair_w.reshape(bsz, -1, 1)
            bin_resp = torch.exp(-0.5 * ((d_flat - centers.view(1, 1, -1)) / sigma).square())
            rdf = (bin_resp * w_flat).sum(dim=1)  # (B, n_rdf_bins)
            rdf = rdf / rdf.sum(dim=-1, keepdim=True).clamp_min(1e-8)

            outs.append(
                torch.cat([gyration_feats, radial_feats, density_feats, rdf], dim=-1)
            )
    return torch.cat(outs, dim=0)
