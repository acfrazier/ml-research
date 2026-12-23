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
    build_anchor_cache,
    collect_cartridge_prompt_stats,
    compile_backbone_lora,
    compile_vacant_expert_cartridge,
    compute_anchor_layer_stats,
    eval_kl_vs_reference,
    eval_nll,
    link_vacant_cartridges,
    materialize_backbone_lora,
    materialize_vacant_cartridge,
    profile_expert_routing,
)

__all__ = [
    "BackboneLoRACartridge",
    "CarveReport",
    "VacantExpertCartridge",
    "build_anchor_cache",
    "carve_olmoe_pullback_cholesky",
    "collect_cartridge_prompt_stats",
    "compile_backbone_lora",
    "compile_vacant_expert_cartridge",
    "compute_anchor_layer_stats",
    "compute_layer_g_pull",
    "count_nonzero_moe_params",
    "eval_kl_vs_reference",
    "eval_nll",
    "link_vacant_cartridges",
    "materialize_backbone_lora",
    "materialize_vacant_cartridge",
    "profile_expert_routing",
]
