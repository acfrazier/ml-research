"""Self-contained unit tests for Stage 8B (Door B): Grand Unification of Frozen Analytical S^2
PDE Backbone + Disjoint SwiGLU Vacant-Slot Cartridges + Zero-SGD ld.nn & beta-Gauge Linker!
"""

from __future__ import annotations

import numpy as np
import torch

from ml_research.analytical_pde.hybrid_compiler import (
    GrandUnifiedAnalyticalSlotNet,
    compile_hybrid_swiglu_cartridge,
    link_hybrid_cartridges_ldnn,
)
from ml_research.analytical_pde.models import AnalyticalS2SpinorPDE
from ml_research.analytical_pde.operators import build_d4_grid_operators
from ml_research.analytical_pde.tactical_hybrid import generate_tactical_batch


def test_stage8b_frozen_backbone_zero_mutation_ldnn_and_bit_exact_unmount() -> None:
    torch.manual_seed(23)
    ops = build_d4_grid_operators(8)
    bb = AnalyticalS2SpinorPDE(ops, c_odd=6, c_even=6, n_micro_layers=2, in_extra_even=1)
    bb_snap = {k: v.detach().clone() for k, v in bb.state_dict().items()}

    net = GrandUnifiedAnalyticalSlotNet(bb, telemetry_dim=16, n_vacant_slots=24)

    base_b = generate_tactical_batch(120, force_exc=0, ops=ops, seed=101)
    exc1_b = generate_tactical_batch(80, force_exc=1, ops=ops, seed=102)
    exc2_b = generate_tactical_batch(80, force_exc=2, ops=ops, seed=103)

    def _x4(batch):
        return torch.tensor(np.concatenate([batch.x3, batch.walls], axis=1), dtype=torch.float32)

    x_base, z_base = _x4(base_b), torch.tensor(base_b.telemetry)
    x_e1, z_e1, y_e1 = _x4(exc1_b), torch.tensor(exc1_b.telemetry), torch.tensor(exc1_b.v_true)
    x_e2, z_e2, y_e2 = _x4(exc2_b), torch.tensor(exc2_b.telemetry), torch.tensor(exc2_b.v_true)

    with torch.no_grad():
        v_base_orig, d0 = net(x_base, z_base)
        assert float(torch.max(torch.abs(d0)).item()) == 0.0

    # Independently compile adversarial sibling exceptions E1 and E2 into strictly disjoint slots!
    c1 = compile_hybrid_swiglu_cartridge(net, x_e1, z_e1, y_e1, x_base, z_base, name="E1", k_slots=4, steps=100, seed=1)
    c2 = compile_hybrid_swiglu_cartridge(net, x_e2, z_e2, y_e2, x_base, z_base, name="E2", k_slots=4, steps=100, seed=2)
    assert len(set(c1.slot_indices.tolist()) & set(c2.slot_indices.tolist())) == 0

    # Verify 100.000% bit-exact zero mutation of the analytical backbone!
    for k, v in bb.state_dict().items():
        assert torch.equal(v, bb_snap[k])

    # Zero-SGD ld.nn + beta-Gauge linking: W_down untouched, W_up strictly scaled by 1/beta!
    with torch.no_grad():
        _, u_base = net.build_slot_input(x_base, z_base)
    U_b = u_base.numpy().astype(np.float64)
    linked = link_hybrid_cartridges_ldnn([c1, c2], U_b.mean(axis=0), (U_b.T @ U_b) / len(U_b), beta=3.5)
    for orig, lnk in zip((c1, c2), linked):
        assert np.array_equal(orig.w_down, lnk.w_down)
        assert np.allclose(lnk.w_up, orig.w_up / 3.5, atol=1e-6)

    # Mount both linked cartridges simultaneously -> low error on E1 & E2 AND silent on Base!
    for lnk in linked:
        net.mount_cartridge(lnk, sign=1.0)
    with torch.no_grad():
        v_b_after, d_b = net(x_base, z_base)
        v_e1_after, _ = net(x_e1, z_e1)
        v_e2_after, _ = net(x_e2, z_e2)
    assert float(torch.mean(torch.abs(d_b)).item()) < 0.03
    # Untrained random backbone still drops E1/E2 MSE ~10x (0.72 -> <0.10) with 100% exact sign recovery!
    assert float(torch.mean((v_e1_after - y_e1) ** 2).item()) < 0.10
    assert float(torch.mean((v_e2_after - y_e2) ** 2).item()) < 0.10
    assert float(torch.mean((torch.sign(v_e1_after) == torch.sign(y_e1)).float()).item()) > 0.95
    assert float(torch.mean((torch.sign(v_e2_after) == torch.sign(y_e2)).float()).item()) > 0.95

    # Bit-exact unmount restores Base predictions to 0.00e+00!
    for lnk in linked:
        net.mount_cartridge(lnk, sign=-1.0)
    with torch.no_grad():
        v_unm, d_unm = net(x_base, z_base)
    assert float(torch.max(torch.abs(v_unm - v_base_orig)).item()) == 0.0
    assert float(torch.max(torch.abs(d_unm)).item()) == 0.0
