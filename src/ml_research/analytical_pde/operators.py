"""Zero-Parameter Analytical D_4 PDE Propagators & Green's Functions on an N x N Grid,
plus UV-Stencil vs. Continuum-IR Green's-Function Decomposition Diagnostics!

Implements the exact analytical operators discovered empirically on 8x8 Othello:
  - Local UV stencils:
      * `I`           (identity)
      * `A_orth`      (1-hop orthogonal cross: N, S, E, W)
      * `A_diag`      (1-hop diagonal X)
      * `A_j1j2`      (frustrated J1-J2 star: A_orth - 0.5 * A_diag)
      * `Q_clover`    (D_4 B_1 four-leaf clover quadrupole: A_orth - A_diag)
      * `A_orth2`     (2-hop orthogonal plus)
  - Continuum IR PDE Green's Functions (EXACT matrix inverses with real board boundaries!):
      * `G_neum_short`, `G_neum_long`:  (-Delta_Neum + kappa^2 I)^{-1}  (reflective walls: corners amplify!)
      * `G_dir_short`,  `G_dir_long`:   (-Delta_Dir  + kappa^2 I)^{-1}  (absorbing walls: corners pinned!)
      * `G_star_neum`:                  (-Delta_J1J2_Neum + kappa^2 I)^{-1} (isotropic 8-neighbor Helmholtz!)
      * `G_clover_ir`:                  G_neum @ Q_clover @ G_neum (long-range quadrupole clover wave!)

Every operator `P in R^{64 x 64}` is:
  1. 100% analytical (ZERO learned spatial parameters!),
  2. Strictly D_4-equivariant (`R P R^T = P` for all 8 dihedral board symmetries `R`!),
  3. Symmetric (`P = P^T`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AnalyticalD4Operators:
    grid_size: int
    names: tuple[str, ...]
    # Stacked `[M, N^2, N^2]` float32 analytical propagators (unit-Frobenius / spectral normalized)
    stack: np.ndarray
    # Raw unnormalized Green's functions for exact PDE identity & corner-a1 Green's diagnostics
    lap_neum: np.ndarray
    lap_dir: np.ndarray
    g_neum_raw: np.ndarray
    g_dir_raw: np.ndarray
    a_orth_raw: np.ndarray
    a_diag_raw: np.ndarray


def _build_adjacencies(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    N = n * n
    A_orth = np.zeros((N, N), dtype=np.float64)
    A_diag = np.zeros((N, N), dtype=np.float64)
    A_orth2 = np.zeros((N, N), dtype=np.float64)
    for r in range(n):
        for c in range(n):
            i = r * n + c
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < n and 0 <= nc < n:
                    A_orth[i, nr * n + nc] = 1.0
                nr2, nc2 = r + 2 * dr, c + 2 * dc
                if 0 <= nr2 < n and 0 <= nc2 < n:
                    A_orth2[i, nr2 * n + nc2] = 1.0
            for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < n and 0 <= nc < n:
                    A_diag[i, nr * n + nc] = 1.0
    return A_orth, A_diag, A_orth2


def build_d4_grid_operators(grid_size: int = 8) -> AnalyticalD4Operators:
    """Construct the exact zero-parameter D_4 analytical propagator basis on an `n x n` grid."""
    N = grid_size * grid_size
    I = np.eye(N, dtype=np.float64)
    A_orth, A_diag, A_orth2 = _build_adjacencies(grid_size)

    # Exact discrete Laplacians (positive semidefinite `-Delta`):
    #   Neumann: diagonal = actual interior degree (zero flux across walls -> corners reflect!)
    #   Dirichlet: diagonal = full 4 (outside-of-board ghost cells pinned to 0 -> corners absorb!)
    L_neum = np.diag(A_orth.sum(axis=1)) - A_orth
    L_dir = 4.0 * I - A_orth

    # 8-neighbor isotropic Laplacian (Neumann) for Helmholtz / Star core
    A_8 = A_orth + 0.5 * A_diag
    L_star_neum = np.diag(A_8.sum(axis=1)) - A_8

    # Exact analytical continuum-IR Helmholtz Green's functions: (L + kappa^2 I)^{-1}
    G_neum_short = np.linalg.inv(L_neum + 1.2 * I)
    G_neum_long = np.linalg.inv(L_neum + 0.25 * I)
    G_dir_short = np.linalg.inv(L_dir + 1.2 * I)
    G_dir_long = np.linalg.inv(L_dir + 0.25 * I)
    G_star_neum = np.linalg.inv(L_star_neum + 0.45 * I)

    # Local UV stencils + D_4 Four-Leaf Clover quadrupole (orthogonal minus diagonal tension!)
    A_j1j2 = A_orth - 0.5 * A_diag
    Q_clover = A_orth - A_diag
    G_clover_ir = G_neum_short @ Q_clover @ G_neum_short

    # Normalize every operator to unit spectral norm (max singular value == 1.0) so scalar layer
    # weights have clean, commensurate scale across UV and IR modes!
    raw_ops = [
        ("identity", I),
        ("uv_orth", A_orth),
        ("uv_diag", A_diag),
        ("uv_j1j2_star", A_j1j2),
        ("uv_clover", Q_clover),
        ("uv_orth2", A_orth2),
        ("ir_g_neum_short", G_neum_short),
        ("ir_g_neum_long", G_neum_long),
        ("ir_g_dir_short", G_dir_short),
        ("ir_g_dir_long", G_dir_long),
        ("ir_g_star_helmholtz", G_star_neum),
        ("ir_g_clover", G_clover_ir),
    ]
    names = tuple(nm for nm, _ in raw_ops)
    normed = []
    for _, M in raw_ops:
        smax = float(np.linalg.norm(M, ord=2))
        normed.append((M / max(smax, 1e-12)).astype(np.float32))

    return AnalyticalD4Operators(
        grid_size=grid_size,
        names=names,
        stack=np.stack(normed, axis=0),
        lap_neum=L_neum.astype(np.float64),
        lap_dir=L_dir.astype(np.float64),
        g_neum_raw=G_neum_long.astype(np.float64),
        g_dir_raw=G_dir_long.astype(np.float64),
        a_orth_raw=A_orth.astype(np.float64),
        a_diag_raw=A_diag.astype(np.float64),
    )


def decompose_propagator_uv_ir(
    K_mat: np.ndarray,
    ops: AnalyticalD4Operators,
) -> dict:
    """Mechanistic UV-vs-IR propagator audit (mirroring @cirnosad Panels b & d)!

    Given an empirical `64 x 64` spatial propagator matrix `K_mat` learned by a trunk:
      - Measures off-diagonal energy in local 1-hop UV stencils vs. long-range (`dist >= 2`) IR tails.
      - Measures corner-`a1` (index 0) self-response ratio `K[0,0] / mean_interior_diag`
        (Neumann reflection > 1 vs. Dirichlet absorption < 1!).
      - Computes exact subspace R^2 projection onto the UV stencil basis vs. the IR Green's basis,
        plus cosine similarity of the corner-`a1` column `K[:, 0]` to `G_Neum[:, 0]`, `G_Dir[:, 0]`,
        and `A_orth[:, 0]`.
    """
    K = np.asarray(K_mat, dtype=np.float64)
    n = ops.grid_size
    N = n * n
    assert K.shape == (N, N)

    # Spatial distance matrix on n x n grid
    coords = np.array([(r, c) for r in range(n) for c in range(n)], dtype=np.float64)
    d_inf = np.max(np.abs(coords[:, None, :] - coords[None, :, :]), axis=-1)

    off_diag = K * (1.0 - np.eye(N))
    tot_off_sq = float(np.sum(off_diag * off_diag)) + 1e-12
    uv_mask = (d_inf == 1.0)
    ir_mask = (d_inf >= 2.0)
    uv_energy_frac = float(np.sum((K * uv_mask) ** 2) / tot_off_sq)
    ir_energy_frac = float(np.sum((K * ir_mask) ** 2) / tot_off_sq)

    # Corner-a1 impulse response (column 0) cosine similarity against canonical propagators
    def _cos(u: np.ndarray, v: np.ndarray) -> float:
        nu = float(np.linalg.norm(u))
        nv = float(np.linalg.norm(v))
        if nu < 1e-12 or nv < 1e-12:
            return 0.0
        return float(np.dot(u, v) / (nu * nv))

    col0 = K[:, 0]
    cos_a1_uv = abs(_cos(col0, ops.a_orth_raw[:, 0] + 0.5 * ops.a_diag_raw[:, 0]))
    cos_a1_neum = abs(_cos(col0, ops.g_neum_raw[:, 0]))
    cos_a1_dir = abs(_cos(col0, ops.g_dir_raw[:, 0]))

    # Corner amplification ratio: |K[0,0]| vs interior center cells
    interior_idx = [r * n + c for r in range(2, n - 2) for c in range(2, n - 2)]
    corner_idx = [0, n - 1, (n - 1) * n, n * n - 1]
    diag_abs = np.abs(np.diag(K))
    corner_ratio = float(np.mean(diag_abs[corner_idx]) / max(float(np.mean(diag_abs[interior_idx])), 1e-8))

    # Full-matrix projection R^2 onto pure UV basis vs pure IR Green's basis
    uv_basis = np.stack([ops.stack[i].ravel() for i, nm in enumerate(ops.names) if nm.startswith("uv_") or nm == "identity"], axis=1)
    ir_basis = np.stack([ops.stack[i].ravel() for i, nm in enumerate(ops.names) if nm.startswith("ir_")], axis=1)
    k_vec = K.ravel()
    k_norm_sq = float(np.dot(k_vec, k_vec)) + 1e-12

    def _proj_r2(B: np.ndarray) -> float:
        coef, *_ = np.linalg.lstsq(B, k_vec, rcond=None)
        recon = B @ coef
        return float(max(0.0, 1.0 - np.sum((k_vec - recon) ** 2) / k_norm_sq))

    return {
        "uv_1hop_energy_frac": round(uv_energy_frac, 4),
        "ir_longrange_energy_frac": round(ir_energy_frac, 4),
        "ir_over_uv_ratio": round(ir_energy_frac / max(uv_energy_frac, 1e-6), 3),
        "cos_a1_uv_stencil": round(cos_a1_uv, 4),
        "cos_a1_g_neum": round(cos_a1_neum, 4),
        "cos_a1_g_dir": round(cos_a1_dir, 4),
        "corner_diag_ratio": round(corner_ratio, 4),
        "matrix_r2_uv_basis": round(_proj_r2(uv_basis), 4),
        "matrix_r2_ir_basis": round(_proj_r2(ir_basis), 4),
    }
