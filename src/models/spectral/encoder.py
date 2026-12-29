"""Map spherical-harmonic coefficients to invariant features for the classifier head."""

import torch
import torch.nn as nn
from e3nn.nn import BatchNorm
from e3nn.o3 import Irreps, Linear, wigner_3j


def build_degree_irreps(multiplicity: int, first_degree: int, last_degree: int) -> Irreps:
    """Build one irrep block for each angular degree in an inclusive range."""
    l_from, l_to = first_degree, last_degree
    return Irreps([(multiplicity, (l, (-1) ** l)) for l in range(l_from, l_to + 1)])


def signed_log1p(f: torch.Tensor) -> torch.Tensor:
    return torch.sign(f) * torch.log1p(f.abs())


def is_valid_bispectrum_triple(first: int, second: int, third: int) -> bool:
    """Return whether a degree triple contributes a non-redundant contraction."""
    return not (
        (first + second + third) % 2 == 1
        and (first == second or second == third)
    )


class SpectralEncoder(nn.Module):
    def __init__(
        self,
        *,
        n_shells: int,
        lmax: int,
        r_max: float,
        n_channels: int,
        n_mix: int,
        bispec_lmax: int,
        gram: str,
    ):
        super().__init__()
        assert gram in ("none", "intensity")
        if n_mix <= 0:
            raise ValueError("n_mix must be > 0")
        self.n_shells = n_shells
        self.n_channels = n_channels
        self.lmax = lmax
        self.r_max = r_max
        self.bispec_lmax = min(bispec_lmax, lmax)
        self.n_mix = n_mix
        self.gram = gram

        irreps_in = build_degree_irreps(n_shells * n_channels, 0, lmax)
        self.in_bn = BatchNorm(irreps_in)
        irreps_mix = build_degree_irreps(n_mix, 0, lmax)
        self.mix = Linear(irreps_in, irreps_mix)
        self.mix_bn = BatchNorm(irreps_mix)

        # triangle rule, l1 <= l2 <= l3, keeping only non-zero contractions
        self.triples = [
            (a, b, c)
            for a in range(self.bispec_lmax + 1)
            for b in range(a, self.bispec_lmax + 1)
            for c in range(b, min(a + b, self.bispec_lmax) + 1)
            if is_valid_bispectrum_triple(a, b, c)
        ]
        D = 2 * self.bispec_lmax + 1
        w = torch.zeros(len(self.triples), D, D, D)
        for i, (a, b, c) in enumerate(self.triples):
            w[i, : 2 * a + 1, : 2 * b + 1, : 2 * c + 1] = wigner_3j(a, b, c).float()
        self.register_buffer("wigner_3j_padded", w)
        t = torch.tensor(self.triples, dtype=torch.long).reshape(-1, 3)
        self.register_buffer("triple_l1", t[:, 0].clone())
        self.register_buffer("triple_l2", t[:, 1].clone())
        self.register_buffer("triple_l3", t[:, 2].clone())
        self.register_buffer(
            "shell_pair_indices", torch.triu_indices(n_shells, n_shells)
        )

        L = lmax + 1
        n_tri = self.shell_pair_indices.shape[1]
        d_gram = L * n_tri if self.gram == "intensity" else 0
        d_pow = L * self.n_mix
        d_bis = len(self.triples) * self.n_mix
        self.out_dim = d_gram + d_pow + d_bis

    # ---------------------------------------------------------------- features
    def gram_features(self, c):
        if self.gram == "none":
            return []

        B = c.shape[0]
        c = c.reshape(B, self.n_shells, self.n_channels, -1)

        parts = []
        for l in range(self.lmax + 1):
            cl = c[..., l * l:(l + 1) ** 2]  # (B, K, C, 2l+1)
            x = cl[:, :, 0]
            g = x @ x.transpose(1, 2)
            parts.append(
                g[
                    :,
                    self.shell_pair_indices[0],
                    self.shell_pair_indices[1],
                ]
            )

        return [torch.cat(parts, -1)]

    def _compute_bispectrum(self, degree_features):
        B, D = degree_features[0].shape[0], 2 * self.bispec_lmax + 1
        T = degree_features[0].new_zeros(
            B, self.n_mix, self.bispec_lmax + 1, D
        )
        for l in range(self.bispec_lmax + 1):
            T[:, :, l, : 2 * l + 1] = degree_features[l]
        Ta, Tb, Tc = (
            T[:, :, self.triple_l1],
            T[:, :, self.triple_l2],
            T[:, :, self.triple_l3],
        )  # (B, m, P, D)
        z = torch.einsum("pmnq,bupq->bupmn", self.wigner_3j_padded, Tc)
        out = (z * Ta.unsqueeze(-1) * Tb.unsqueeze(-2)).sum((-1, -2))  # (B, m, P)
        return [out.permute(0, 2, 1).flatten(1)]                            # triple-major, channel-minor

    def features(self, c):
        """c: (B, K*C, (lmax+1)^2) -> (B, out_dim) invariant features (signed-log).

        Column order: [gram | power spectrum | bispectrum (triple-major, channel-minor)].
        """
        B = c.shape[0]
        parts = self.gram_features(c)

        h = torch.cat([c[..., l * l:(l + 1) ** 2].reshape(B, -1) for l in range(self.lmax + 1)], -1)
        h = self.mix_bn(self.mix(self.in_bn(h)))
        ts, off = [], 0
        for l in range(self.lmax + 1):
            n = self.n_mix * (2 * l + 1)
            ts.append(h[:, off:off + n].reshape(B, self.n_mix, 2 * l + 1))
            off += n

        for t in ts:
            parts.append((t * t).sum(-1))

        if self.triples:
            parts += self._compute_bispectrum(ts)
        return signed_log1p(torch.cat(parts, -1))

    def forward(self, c):
        # features stay fp32 (SH / tensor products are touchy in bf16)
        with torch.autocast(device_type=c.device.type, enabled=False):
            return self.features(c.float())