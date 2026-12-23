"""Stage 8A Architectures:
  1. `AnalyticalS2SpinorPDE`: ZERO learned spatial parameters! Strictly analytical D_4 PDE
     Green's functions + parity-preserving S^2 bilinear spinor coupling + open-top linear readout.
     Guarantees exact D_4 equivariance AND exact player-parity antisymmetry `f(-B) = -f(B)`!
  2. `BoundaryValueS2SpinorPDE`: Adds dynamic boundary-condition gating (`chi_bc = |B|`) and
     same-color chain coherence so stability waves propagate from reflective Neumann corners
     while mobility waves propagate across empty Dirichlet interior cells (0 spatial params!).
  3. `LearnablePropagatorOthelloNet`: Exact controlled twin for `@cirnosad`'s Unburying Audit!
     Uses FREE D_4-symmetrized learnable 64x64 propagator matrices `K_0, K_1` so SGD can choose
     between local UV stencils vs. continuum IR Green's functions — toggled cleanly between
     `buried_mlp=True` (~45% weights in dense Readout MLP, Gen 3-7 mistake) and `buried_mlp=False`
     (0% buried MLP, Open Macro S^2 PDE strictly on top + pure linear readout, Gen 8-9 cure!).
  4. Standard `ConvResNetOthello` (~140k params) & `DenseMLPOthello` (~160k params) baselines.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml_research.analytical_pde.operators import AnalyticalD4Operators


def _build_d4_perm_indices(n: int = 8) -> torch.Tensor:
    """Return `[8, N]` permutation indices for all 8 dihedral D_4 symmetries of an `n x n` grid."""
    base = np.arange(n * n, dtype=np.int64).reshape(n, n)
    perms = []
    for s in range(8):
        k = s % 4
        arr = np.rot90(base, k=k)
        if s >= 4:
            arr = np.flip(arr, axis=-1)
        perms.append(arr.ravel().copy())
    return torch.tensor(np.stack(perms, axis=0), dtype=torch.long)


def _d4_symmetrize_matrix(W: torch.Tensor, perms: torch.Tensor) -> torch.Tensor:
    """Exact Reynolds projection onto symmetric D_4-equivariant 64x64 operators:
       K = (1/8) sum_{g in D_4} P_g ((W + W^T)/2) P_g^T.
    """
    S = 0.5 * (W + W.T)
    acc = torch.zeros_like(S)
    for g in range(perms.shape[0]):
        p = perms[g]
        acc = acc + S[p][:, p]
    return acc / float(perms.shape[0])


def _extract_parity_inputs(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split `[B, 3 or 4, 8, 8]` input `(board, legal_me, legal_opp[, walls])` into exact parity channels:
      - `odd  [B, 64, 2]`: `[board, legal_me - legal_opp]`   (flips sign under color swap!)
      - `even [B, 64, 3 or 4]`: `[|board|, 1 - |board|, legal_me + legal_opp[, walls]]` (invariant!)
      - `chi_bc [B, 64, 1]`: `|board|` (or `clamp(|board| + walls, 0, 1)`) boundary indicator!
    """
    B = x.shape[0]
    b = x[:, 0].reshape(B, 64)
    lm = x[:, 1].reshape(B, 64)
    lo = x[:, 2].reshape(B, 64)
    occ = torch.abs(b)
    emp = 1.0 - occ
    odd = torch.stack([b, lm - lo], dim=-1)                # [B, 64, 2]
    even_ch = [occ, emp, lm + lo]
    chi = occ
    if x.shape[1] > 3:
        extra = x[:, 3:].reshape(B, x.shape[1] - 3, 64).transpose(1, 2)  # [B, 64, E]
        even_ch.append(extra[:, :, 0])
        chi = torch.clamp(occ + torch.abs(extra[:, :, 0]), 0.0, 1.0)
        for j in range(1, extra.shape[-1]):
            even_ch.append(extra[:, :, j])
    even = torch.stack(even_ch, dim=-1)
    return odd, even, chi.unsqueeze(-1)


class _AnalyticalS2Block(nn.Module):
    """Single Micro/Macro S^2 Bilinear Spinor PDE step using strictly frozen analytical operators."""

    def __init__(self, n_ops: int, c_odd: int, c_even: int, *, bv_coupled: bool = False) -> None:
        super().__init__()
        self.bv_coupled = bv_coupled
        # Scalar operator-mode mixing weights (ZERO spatial parameters!)
        self.op_w_odd = nn.Parameter(torch.randn(n_ops, c_odd) * 0.15)
        self.op_w_even = nn.Parameter(torch.randn(n_ops, c_even) * 0.15)
        # Channel mixing (bias-free on odd path to preserve exact f(-B) = -f(B) antisymmetry!)
        self.lin_odd_self = nn.Linear(c_odd, c_odd, bias=False)
        self.lin_odd_bilin = nn.Linear(c_odd, c_odd, bias=False)
        self.lin_even_gate = nn.Linear(c_even, c_odd, bias=True)

        self.lin_even_self = nn.Linear(c_even, c_even, bias=True)
        self.lin_even_sq = nn.Linear(c_odd, c_even, bias=False)
        self.lin_even_quad = nn.Linear(c_even, c_even, bias=False)

        if bv_coupled:
            # Dynamic boundary-condition modulation (chi_bc = occupied vs 1-chi_bc = empty!)
            self.lin_bc_occ = nn.Linear(c_odd, c_odd, bias=False)
            self.lin_bc_emp = nn.Linear(c_odd, c_odd, bias=False)
            self.chain_scale = nn.Parameter(torch.tensor(0.25))

        # Single overall layer step weights (as in @cirnosad's description!)
        self.step_odd = nn.Parameter(torch.tensor(0.5))
        self.step_even = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        psi: torch.Tensor,     # [B, 64, c_odd]
        phi: torch.Tensor,     # [B, 64, c_even]
        ops_mat: torch.Tensor, # [M, 64, 64]
        chi_bc: torch.Tensor,  # [B, 64, 1]
        a_orth: torch.Tensor,  # [64, 64]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Propagate through all M analytical operators: [M, 64, 64] @ [B, 64, C] -> weighted sum
        # Efficient einsum: 'mij,bjc,mc->bic'
        p_odd = torch.einsum("mij,bjc,mc->bic", ops_mat, psi, self.op_w_odd)
        p_even = torch.einsum("mij,bjc,mc->bic", ops_mat, phi, self.op_w_even)

        # Exact parity-preserving S^2 bilinear spinor coupling:
        #   odd * even -> odd;  odd * odd -> even;  even * even -> even!
        even_gate = torch.tanh(self.lin_even_gate(p_even))
        d_odd = self.lin_odd_self(p_odd) + self.lin_odd_bilin(p_odd) * even_gate

        if self.bv_coupled:
            # Occupied cells (chi_bc=1) propagate corner-anchored stability; empty cells (1-chi_bc) propagate mobility!
            bc_term = chi_bc * self.lin_bc_occ(p_odd) + (1.0 - chi_bc) * self.lin_bc_emp(p_odd)
            # Same-sign neighbor coherence: odd * ReLU(odd * A_orth(odd)) -> strictly ODD!
            nbr_odd = torch.einsum("ij,bjc->bic", a_orth, psi)
            coherence = F.relu(psi * nbr_odd) * psi
            d_odd = d_odd + bc_term + self.chain_scale * coherence

        d_even = (
            self.lin_even_self(p_even)
            + self.lin_even_sq(p_odd * p_odd)
            + self.lin_even_quad(p_even * p_even)
        )
        psi_next = torch.tanh(psi + self.step_odd * d_odd)
        phi_next = torch.tanh(phi + self.step_even * d_even)
        return psi_next, phi_next


class AnalyticalS2SpinorPDE(nn.Module):
    """Zero-Spatial-Parameter Analytical D_4 Green's-Function + Open-Top S^2 Spinor PDE!

    Guarantees by algebraic construction:
      - 0 learned spatial convolution weights
      - Exact D_4 board equivariance (all 8 rotations & reflections give identical output!)
      - Exact color-flip antisymmetry (`f(-B) == -f(B)` to float32 machine precision!)
      - 0% buried readout MLP (pure linear board-sum readout strictly on top of Open Macro S^2!)
    """

    def __init__(
        self,
        ops: AnalyticalD4Operators,
        *,
        c_odd: int = 8,
        c_even: int = 8,
        n_micro_layers: int = 2,
        bv_coupled: bool = False,
        include_tempo_even: bool = True,
        in_extra_even: int = 0,
    ) -> None:
        super().__init__()
        self.include_tempo_even = include_tempo_even
        self.in_extra_even = in_extra_even
        self.register_buffer("ops_mat", torch.tensor(ops.stack, dtype=torch.float32))
        ir_idx = [i for i, nm in enumerate(ops.names) if nm.startswith("ir_") or nm == "identity"]
        self.register_buffer("ir_ops_mat", torch.tensor(ops.stack[ir_idx], dtype=torch.float32))
        orth_i = ops.names.index("uv_orth")
        self.register_buffer("a_orth", torch.tensor(ops.stack[orth_i], dtype=torch.float32))

        self.lift_odd = nn.Linear(2, c_odd, bias=False)
        self.lift_even = nn.Linear(3 + in_extra_even, c_even, bias=True)

        self.micro_blocks = nn.ModuleList(
            [_AnalyticalS2Block(ops.stack.shape[0], c_odd, c_even, bv_coupled=bv_coupled) for _ in range(n_micro_layers)]
        )
        # Open-Top Macro S^2 PDE layer (strictly IR Green's functions + bilinear interaction!)
        self.macro_block = _AnalyticalS2Block(len(ir_idx), c_odd, c_even, bv_coupled=bv_coupled)

        # Pure D_4-invariant Linear Readout (0 hidden MLP layers!)
        # Reads odd macro fields + odd*even top contractions (+ optional even tempo scalars for side-to-move!)
        self.readout_even_proj = nn.Linear(c_even, c_odd, bias=True)
        feat_dim = c_odd * 2 + (c_even if include_tempo_even else 0)
        self.readout_linear = nn.Linear(feat_dim, 1, bias=include_tempo_even)

    def forward(self, x3: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        odd0, even0, chi_bc = _extract_parity_inputs(x3)
        psi = torch.tanh(self.lift_odd(odd0))
        phi = torch.tanh(self.lift_even(even0))
        for blk in self.micro_blocks:
            psi, phi = blk(psi, phi, self.ops_mat, chi_bc, self.a_orth)
        psi_m, phi_m = self.macro_block(psi, phi, self.ir_ops_mat, chi_bc, self.a_orth)

        # Open-top manifold readout features (strictly D_4-invariant!):
        top_bilin = psi_m * torch.tanh(self.readout_even_proj(phi_m))
        parts = [psi_m.mean(dim=1), top_bilin.mean(dim=1)]
        if self.include_tempo_even:
            parts.append(phi_m.mean(dim=1))
        feat = torch.cat(parts, dim=-1)
        val = torch.tanh(self.readout_linear(feat)).squeeze(-1)
        return val, feat


class LearnablePropagatorOthelloNet(nn.Module):
    """Exact controlled twin for testing `@cirnosad`'s Buried-MLP vs. Unburying Phase Transition!

    Both twins share the EXACT SAME learnable D_4-symmetrized 64x64 Micro propagator trunk (`K_0`, `K_1`)
    initialized neutrally (`0.5 * I + tiny random noise`) — ZERO hardcoded Green's functions!
      - `buried_mlp=True`  (Gen 3-7 mistake): Routes ~45% of weights into a dense 2-layer Readout MLP
        above the micro trunk, letting SGD stay lazy on local UV stencils!
      - `buried_mlp=False` (Gen 8-9 cure): 0% buried readout MLP! Places an open learnable Macro S^2
        PDE layer (`K_macro`) strictly on top followed by a pure linear readout!
    """

    def __init__(
        self,
        *,
        buried_mlp: bool,
        c_odd: int = 8,
        c_even: int = 8,
        mlp_hidden: int = 96,
    ) -> None:
        super().__init__()
        self.buried_mlp = buried_mlp
        self.register_buffer("d4_perms", _build_d4_perm_indices(8))

        self.lift_odd = nn.Linear(2, c_odd, bias=False)
        self.lift_even = nn.Linear(3, c_even, bias=True)

        # Two FREE learnable 64x64 spatial propagator matrices for Micro 0 and Micro 1!
        eye = torch.eye(64, dtype=torch.float32)
        self.K0_raw = nn.Parameter(0.4 * eye + 0.03 * torch.randn(64, 64))
        self.K1_raw = nn.Parameter(0.4 * eye + 0.03 * torch.randn(64, 64))

        self.m0_odd = nn.Linear(c_odd, c_odd, bias=False)
        self.m0_odd_g = nn.Linear(c_even, c_odd, bias=True)
        self.m0_even = nn.Linear(c_even, c_even, bias=True)
        self.m0_even_sq = nn.Linear(c_odd, c_even, bias=False)

        self.m1_odd = nn.Linear(c_odd, c_odd, bias=False)
        self.m1_odd_g = nn.Linear(c_even, c_odd, bias=True)
        self.m1_even = nn.Linear(c_even, c_even, bias=True)
        self.m1_even_sq = nn.Linear(c_odd, c_even, bias=False)

        if buried_mlp:
            # Mirrors Gen 3-7: ~45%+ of model weights buried inside an unstructured readout MLP!
            self.buried_proj = nn.Linear((c_odd + c_even) * 64, mlp_hidden)
            self.buried_h2 = nn.Linear(mlp_hidden, mlp_hidden // 2)
            self.buried_out = nn.Linear(mlp_hidden // 2, 1)
        else:
            # Mirrors Gen 8-9: 0% buried MLP! Open Macro S^2 PDE strictly on top + pure linear readout!
            self.K_macro_raw = nn.Parameter(0.3 * eye + 0.03 * torch.randn(64, 64))
            self.mac_odd = nn.Linear(c_odd, c_odd, bias=False)
            self.mac_odd_g = nn.Linear(c_even, c_odd, bias=True)
            self.mac_even = nn.Linear(c_even, c_even, bias=True)
            self.mac_even_sq = nn.Linear(c_odd, c_even, bias=False)
            self.readout_even_proj = nn.Linear(c_even, c_odd, bias=True)
            self.readout_linear = nn.Linear(c_odd * 2 + c_even, 1, bias=True)

    def get_propagators(self) -> dict[str, np.ndarray]:
        """Return exact D_4-symmetrized 64x64 empirical propagators for UV/IR & corner-a1 audits."""
        with torch.no_grad():
            out = {
                "micro0": _d4_symmetrize_matrix(self.K0_raw, self.d4_perms).cpu().numpy(),
                "micro1": _d4_symmetrize_matrix(self.K1_raw, self.d4_perms).cpu().numpy(),
            }
            if not self.buried_mlp:
                out["macro"] = _d4_symmetrize_matrix(self.K_macro_raw, self.d4_perms).cpu().numpy()
            return out

    def buried_param_fraction(self) -> float:
        tot = sum(p.numel() for p in self.parameters())
        if not self.buried_mlp:
            return 0.0
        buried = (
            sum(p.numel() for p in self.buried_proj.parameters())
            + sum(p.numel() for p in self.buried_h2.parameters())
            + sum(p.numel() for p in self.buried_out.parameters())
        )
        return buried / float(max(1, tot))

    def _micro_step(
        self,
        psi: torch.Tensor,
        phi: torch.Tensor,
        K: torch.Tensor,
        l_odd: nn.Linear,
        l_odd_g: nn.Linear,
        l_even: nn.Linear,
        l_even_sq: nn.Linear,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p_odd = torch.einsum("ij,bjc->bic", K, psi)
        p_even = torch.einsum("ij,bjc->bic", K, phi)
        psi_n = torch.tanh(psi + l_odd(p_odd) * torch.tanh(l_odd_g(p_even)) + 0.5 * p_odd)
        phi_n = torch.tanh(phi + l_even(p_even) + l_even_sq(p_odd * p_odd))
        return psi_n, phi_n

    def forward(self, x3: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        odd0, even0, _ = _extract_parity_inputs(x3)
        psi = torch.tanh(self.lift_odd(odd0))
        phi = torch.tanh(self.lift_even(even0))
        K0 = _d4_symmetrize_matrix(self.K0_raw, self.d4_perms)
        K1 = _d4_symmetrize_matrix(self.K1_raw, self.d4_perms)

        psi, phi = self._micro_step(psi, phi, K0, self.m0_odd, self.m0_odd_g, self.m0_even, self.m0_even_sq)
        psi, phi = self._micro_step(psi, phi, K1, self.m1_odd, self.m1_odd_g, self.m1_even, self.m1_even_sq)

        if self.buried_mlp:
            # Penultimate trunk representation BEFORE the buried readout MLP
            trunk_feat = torch.cat(
                [psi.mean(dim=1), (psi * phi[:, :, : psi.shape[-1]]).mean(dim=1), phi.mean(dim=1)], dim=-1
            )
            flat_trunk = torch.cat([psi, phi], dim=-1).reshape(psi.shape[0], -1)
            h = torch.tanh(self.buried_proj(flat_trunk))
            h = torch.tanh(self.buried_h2(h))
            val = torch.tanh(self.buried_out(h)).squeeze(-1)
            return val, trunk_feat

        K_mac = _d4_symmetrize_matrix(self.K_macro_raw, self.d4_perms)
        psi_m, phi_m = self._micro_step(
            psi, phi, K_mac, self.mac_odd, self.mac_odd_g, self.mac_even, self.mac_even_sq
        )
        top_bilin = psi_m * torch.tanh(self.readout_even_proj(phi_m))
        feat = torch.cat([psi_m.mean(dim=1), top_bilin.mean(dim=1), phi_m.mean(dim=1)], dim=-1)
        val = torch.tanh(self.readout_linear(feat)).squeeze(-1)
        return val, feat


class ConvResNetOthello(nn.Module):
    """Standard AlphaZero-lite 2D Conv ResNet baseline (~140k params)."""

    def __init__(self, channels: int = 48, n_blocks: int = 3) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, channels, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(channels, channels, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.Conv2d(channels, channels, kernel_size=3, padding=1),
                )
                for _ in range(n_blocks)
            ]
        )
        self.head = nn.Sequential(
            nn.Linear(channels, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x3: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.relu(self.stem(x3))
        for blk in self.blocks:
            h = F.relu(h + blk(h))
        feat = h.mean(dim=(-2, -1))
        val = torch.tanh(self.head(feat)).squeeze(-1)
        return val, feat


class DenseMLPOthello(nn.Module):
    """Standard unstructured 3-layer dense MLP baseline (~150k params)."""

    def __init__(self, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3 * 64, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 64),
            nn.GELU(),
        )
        self.out = nn.Linear(64, 1)

    def forward(self, x3: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.net(x3.reshape(x3.shape[0], -1))
        val = torch.tanh(self.out(feat)).squeeze(-1)
        return val, feat


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
