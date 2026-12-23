"""Stage 8A (Door A): Zero-Parameter Analytical Propagators, Open-Top S^2 Spinor PDEs,
and the Buried-MLP -> IR Green's Function Unburying Phase Transition on Real 8x8 Othello.
"""

from ml_research.analytical_pde.hybrid_compiler import (
    GrandUnifiedAnalyticalSlotNet,
    HybridSwiGLUCartridge,
    compile_hybrid_swiglu_cartridge,
    link_hybrid_cartridges_ldnn,
)
from ml_research.analytical_pde.operators import (
    AnalyticalD4Operators,
    build_d4_grid_operators,
    decompose_propagator_uv_ir,
)
from ml_research.analytical_pde.othello import (
    OthelloDataset,
    apply_d4_symmetry,
    board_canonical_key,
    exact_legal_moves_mask,
    generate_othello_dataset,
    initial_board,
    play_match_arena,
    play_move,
)
from ml_research.analytical_pde.tactical_hybrid import (
    TacticalHybridBatch,
    generate_tactical_batch,
)

__all__ = [
    "AnalyticalD4Operators",
    "GrandUnifiedAnalyticalSlotNet",
    "HybridSwiGLUCartridge",
    "OthelloDataset",
    "TacticalHybridBatch",
    "apply_d4_symmetry",
    "board_canonical_key",
    "build_d4_grid_operators",
    "compile_hybrid_swiglu_cartridge",
    "decompose_propagator_uv_ir",
    "exact_legal_moves_mask",
    "generate_othello_dataset",
    "generate_tactical_batch",
    "initial_board",
    "link_hybrid_cartridges_ldnn",
    "play_match_arena",
    "play_move",
]
