"""Self-contained unit tests for Stage 8A (Door A):
  - Exact 8x8 Othello bitboard rules, D_4 symmetry, and odd evaluation antisymmetry
  - Exact PDE identities `(L + kappa^2 I) G = I` and Neumann corner amplification vs Dirichlet pinning
  - Exact D_4 equivariance AND exact color-flip antisymmetry `f(-B) == -f(B)` for Analytical S^2 PDEs
  - Buried-MLP parameter audit (~40-60% buried vs 0.0% open-top) and UV-vs-IR propagator decomposition
"""

from __future__ import annotations

import numpy as np
import torch

from ml_research.analytical_pde.models import (
    AnalyticalS2SpinorPDE,
    ConvResNetOthello,
    LearnablePropagatorOthelloNet,
    count_params,
)
from ml_research.analytical_pde.operators import build_d4_grid_operators, decompose_propagator_uv_ir
from ml_research.analytical_pde.othello import (
    apply_d4_symmetry,
    board_canonical_key,
    eval_board_oracle,
    exact_legal_moves_mask,
    generate_othello_dataset,
    initial_board,
    play_move,
)


def test_othello_rules_d4_and_exact_antisymmetry() -> None:
    b0 = initial_board()
    leg = exact_legal_moves_mask(b0)
    # Standard Othello opening has exactly 4 legal moves: (2,3), (3,2), (4,5), (5,4)
    assert int(leg.sum()) == 4
    assert leg[2, 3] and leg[3, 2] and leg[4, 5] and leg[5, 4]

    # Playing (2, 3) flips (3, 3) and swaps perspective -> 1 disc for next player, 4 for prev player
    b1 = play_move(b0, 2, 3)
    assert int((b1 == 1).sum()) == 1
    assert int((b1 == -1).sum()) == 4

    # Static depth-0 eval is strictly odd under color swap; search eval is strictly D_4-invariant!
    v0 = eval_board_oracle(b1, depth=0)
    v0_neg = eval_board_oracle(-b1, depth=0)
    assert abs(v0 + v0_neg) < 1e-6

    v1 = eval_board_oracle(b1, depth=2)
    k0 = board_canonical_key(b1)
    for s in range(8):
        bs = apply_d4_symmetry(b1, s)
        assert board_canonical_key(bs) == k0
        assert abs(eval_board_oracle(bs, depth=2) - v1) < 1e-6

    # Strict D_4 train/test deduplication
    ds = generate_othello_dataset(n_train=40, n_test=16, search_depth=1, seed=7)
    tr_keys = {board_canonical_key(b.astype(np.int8)) for b in ds.boards_train}
    te_keys = {board_canonical_key(b.astype(np.int8)) for b in ds.boards_test}
    assert len(tr_keys & te_keys) == 0


def test_analytical_d4_greens_identities_and_uv_ir_audit() -> None:
    ops = build_d4_grid_operators(8)
    N = 64
    I = np.eye(N)
    # Exact PDE Green's function identities: (L + 0.25 I) G_raw == I
    assert np.allclose((ops.lap_neum + 0.25 * I) @ ops.g_neum_raw, I, atol=1e-10)
    assert np.allclose((ops.lap_dir + 0.25 * I) @ ops.g_dir_raw, I, atol=1e-10)

    # Reflective Neumann boundary amplifies corner a1 > interior center; absorbing Dirichlet damps corner < interior!
    assert ops.g_neum_raw[0, 0] > ops.g_neum_raw[27, 27] * 1.4
    assert ops.g_dir_raw[0, 0] < ops.g_dir_raw[27, 27] * 0.80

    # UV vs IR propagator decomposition cleanly distinguishes UV stencil from Neumann Green's function
    uv_rep = decompose_propagator_uv_ir(ops.a_orth_raw, ops)
    ir_rep = decompose_propagator_uv_ir(ops.g_neum_raw, ops)
    assert uv_rep["uv_1hop_energy_frac"] > 0.99
    assert uv_rep["ir_longrange_energy_frac"] < 0.01
    assert ir_rep["ir_longrange_energy_frac"] > 0.30
    assert ir_rep["cos_a1_g_neum"] > 0.999
    assert ir_rep["corner_diag_ratio"] > 1.4


def test_analytical_s2_pde_exact_d4_equivariance_and_parity_antisymmetry() -> None:
    torch.manual_seed(11)
    ops = build_d4_grid_operators(8)
    for bv in (False, True):
        model = AnalyticalS2SpinorPDE(
            ops, c_odd=6, c_even=6, n_micro_layers=2, bv_coupled=bv, include_tempo_even=False
        )
        model.eval()
        # Generate a non-symmetric midgame board
        ds = generate_othello_dataset(n_train=4, n_test=2, search_depth=1, seed=13)
        b = ds.boards_train[0]
        lm = ds.legal_train[0]
        lo = ds.opp_legal_train[0]
        x = torch.tensor(np.stack([b, lm, lo], axis=0)[None], dtype=torch.float32)
        x_flip = torch.tensor(np.stack([-b, lo, lm], axis=0)[None], dtype=torch.float32)

        with torch.no_grad():
            v0, _ = model(x)
            v_neg, _ = model(x_flip)
            # Exact player-parity antisymmetry: f(-B) == -f(B)!
            assert abs(float(v0.item()) + float(v_neg.item())) < 1e-5

            # Exact D_4 symmetry invariance across all 8 rotations & reflections!
            for s in range(8):
                xs = torch.tensor(
                    np.stack([apply_d4_symmetry(b, s), apply_d4_symmetry(lm, s), apply_d4_symmetry(lo, s)], axis=0)[None],
                    dtype=torch.float32,
                )
                vs, _ = model(xs)
                assert abs(float(vs.item()) - float(v0.item())) < 1e-5


def test_buried_vs_open_top_learnable_propagator_audit() -> None:
    torch.manual_seed(19)
    m_buried = LearnablePropagatorOthelloNet(buried_mlp=True, c_odd=8, c_even=8, mlp_hidden=96)
    m_open = LearnablePropagatorOthelloNet(buried_mlp=False, c_odd=8, c_even=8)
    m_conv = ConvResNetOthello(channels=48, n_blocks=3)

    # Buried model routes >40% weights into readout MLP (Gen 3-7); Open-Top has 0.0% buried!
    assert m_buried.buried_param_fraction() > 0.40
    assert m_open.buried_param_fraction() == 0.0
    # Analytical S^2 PDE is >50x smaller than standard ConvResNet!
    ops = build_d4_grid_operators(8)
    m_ana = AnalyticalS2SpinorPDE(ops, c_odd=8, c_even=8, n_micro_layers=2, bv_coupled=True)
    assert count_params(m_ana) < count_params(m_conv) / 50.0
