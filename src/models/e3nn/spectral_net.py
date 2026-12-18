"""SpectralNet: SH coefficients (B, K*C, (lmax+1)^2) -> invariant features (B, d_in).

The classifier head lives in ConfigurableSpectralModel. `norm` is not used here.
Final config after HPO: gram="density", pow_mode="diag", triples="nonzero",
n_mix=16, bispec_lmax=6, in_bn=False, mix_bn=True. Other values are kept for ablations."""

import torch
import torch.nn as nn
from e3nn.nn import BatchNorm
from e3nn.o3 import Irreps, Linear, wigner_3j


def build_degree_irreps(multiplicity: int, first_degree: int, last_degree: int) -> Irreps:
    """Build one irrep block for each angular degree in an inclusive range."""
    l_from, l_to = first_degree, last_degree
    return Irreps([(multiplicity, (l, (-1) ** l)) for l in range(l_from, l_to + 1)])


def slog(f: torch.Tensor) -> torch.Tensor:
    return torch.sign(f) * torch.log1p(f.abs())


def is_valid_bispectrum_triple(first: int, second: int, third: int, mode: str) -> bool:
    """Return whether a degree triple contributes a non-redundant contraction."""
    odd = (first + second + third) % 2 == 1
    if mode == "all":
        return True
    if mode == "even":
        return not odd
    return not (odd and (first == second or second == third))  # "nonzero"


class SpectralNet(nn.Module):
    def __init__(
        self,
        n_shells: int = 16,
        lmax: int = 6,
        r_max: float = 1.0,
        n_channels: int = 3,
        n_mix: int = 32,
        bispec_lmax: int = 6,
        drop_l0_triples: bool = False,
        triples: str = "all",
        pow_mode: str = "diag",
        gram: str = "density",
        norm: str = "layer",
        in_bn: bool = True,
        mix_bn: bool = True,
    ):
        super().__init__()
        assert gram in ("none", "density", "all")
        assert norm in ("layer", "batch")
        assert triples in ("all", "nonzero", "even") and pow_mode in ("diag", "none")
        K, C = n_shells, n_channels
        self.K, self.C, self.lmax, self.r_max = K, C, lmax, r_max
        self.bl = min(bispec_lmax, lmax)
        self.gram, self.pow_mode = gram, pow_mode
        self.m = n_mix if n_mix > 0 else K * C  # channels per degree after the (optional) mix

        irreps_in = build_degree_irreps(K * C, 0, lmax)
        self.in_bn = BatchNorm(irreps_in) if in_bn else nn.Identity()
        if n_mix > 0:
            irreps_mix = build_degree_irreps(n_mix, 0, lmax)
            self.mix = Linear(irreps_in, irreps_mix)
            self.mix_bn = BatchNorm(irreps_mix) if mix_bn else nn.Identity()
        else:
            self.mix, self.mix_bn = nn.Identity(), nn.Identity()

        # triangle rule, l1 <= l2 <= l3, both parities, then the optional filters
        self.triples = [
            (a, b, c)
            for a in range(self.bl + 1)
            for b in range(a, self.bl + 1)
            for c in range(b, min(a + b, self.bl) + 1)
            if not (drop_l0_triples and a == 0)
            and is_valid_bispectrum_triple(a, b, c, triples)
        ]
        D = 2 * self.bl + 1
        w = torch.zeros(len(self.triples), D, D, D)
        for i, (a, b, c) in enumerate(self.triples):
            w[i, : 2 * a + 1, : 2 * b + 1, : 2 * c + 1] = wigner_3j(a, b, c).float()
        self.register_buffer("w3j_pad", w)
        t = torch.tensor(self.triples, dtype=torch.long).reshape(-1, 3)
        self.register_buffer("tA", t[:, 0].clone())
        self.register_buffer("tB", t[:, 1].clone())
        self.register_buffer("tC", t[:, 2].clone())
        self.register_buffer("iu_k", torch.triu_indices(K, K))

        L = lmax + 1
        n_tri = self.iu_k.shape[1]
        d_gram = {"none": 0, "density": L * n_tri, "all": C * L * n_tri}[gram]
        self.d_pow = {"diag": L * self.m, "none": 0}[pow_mode]
        d_bis = len(self.triples) * self.m
        self.d_in = d_gram + self.d_pow + d_bis

    # ---------------------------------------------------------------- features
    def gram_features(self, c):
        if self.gram == "none":
            return []

        B = c.shape[0]
        c = c.reshape(B, self.K, self.C, -1)
        
        if self.gram == "density":
            channels = [0]
        else: 
            channels = range(self.C)

        parts = []
        for l in range(self.lmax + 1):
            cl = c[..., l * l:(l + 1) ** 2]  # (B, K, C, 2l+1)
            for ch in channels:
                x = cl[:, :, ch]
                g = x @ x.transpose(1, 2)
                parts.append(g[:, self.iu_k[0], self.iu_k[1]])

        return [torch.cat(parts, -1)]
    
    def _bispec(self, ts):
        B, D = ts[0].shape[0], 2 * self.bl + 1
        T = ts[0].new_zeros(B, self.m, self.bl + 1, D)
        for l in range(self.bl + 1):
            T[:, :, l, : 2 * l + 1] = ts[l]
        Ta, Tb, Tc = T[:, :, self.tA], T[:, :, self.tB], T[:, :, self.tC]   # (B, m, P, D)
        z = torch.einsum("pmnq,bupq->bupmn", self.w3j_pad, Tc)
        out = (z * Ta.unsqueeze(-1) * Tb.unsqueeze(-2)).sum((-1, -2))       # (B, m, P)
        return [out.permute(0, 2, 1).flatten(1)]                            # triple-major, channel-minor

    def features(self, c):
        """c: (B, K*C, (lmax+1)^2) -> (B, d_in) invariant features (signed-log).

        Column order: [gram | power spectrum | bispectrum (triple-major, channel-minor)].
        """
        B = c.shape[0]
        parts = self.gram_features(c)

        h = torch.cat([c[..., l * l:(l + 1) ** 2].reshape(B, -1) for l in range(self.lmax + 1)], -1)
        h = self.mix_bn(self.mix(self.in_bn(h)))
        ts, off = [], 0
        for l in range(self.lmax + 1):
            n = self.m * (2 * l + 1)
            ts.append(h[:, off:off + n].reshape(B, self.m, 2 * l + 1))
            off += n

        if self.pow_mode == "diag":
            for t in ts:
                parts.append((t * t).sum(-1))

        if self.triples:
            parts += self._bispec(ts)
        parts = [p if p.dim() == 2 else p.unsqueeze(-1) for p in parts]
        return slog(torch.cat(parts, -1))

    def forward(self, c):
        # features stay fp32 (SH / tensor products are touchy in bf16)
        with torch.autocast(device_type=c.device.type, enabled=False):
            return self.features(c.float())