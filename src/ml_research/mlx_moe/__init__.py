"""Stage 4C: Real-Metal MLX Zero-SGD Pullback Cholesky Carving & Vacant-Expert Cartridge Compiler."""

from ml_research.mlx_moe.carver import (
    CarveReport,
    carve_olmoe_pullback_cholesky,
    compute_layer_g_pull,
    count_nonzero_moe_params,
)
from ml_research.mlx_moe.slot_compiler import (
    BackboneLoRACartridge,
    VacantExpertCartridge,
    compile_backbone_lora,
    compile_vacant_expert_cartridge,
    eval_kl_vs_reference,
    eval_nll,
    materialize_backbone_lora,
    materialize_vacant_cartridge,
    profile_expert_routing,
)

__all__ = [
    "BackboneLoRACartridge",
    "CarveReport",
    "VacantExpertCartridge",
    "carve_olmoe_pullback_cholesky",
    "compile_backbone_lora",
    "compile_vacant_expert_cartridge",
    "compute_layer_g_pull",
    "count_nonzero_moe_params",
    "eval_kl_vs_reference",
    "eval_nll",
    "materialize_backbone_lora",
    "materialize_vacant_cartridge",
    "profile_expert_routing",
]
