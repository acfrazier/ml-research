"""Stage 4B: Real-Metal Frontier MoE Forensics (MXFP4/NVFP4) & PEFT LoRA Spectral X-Ray / Sanitizer."""

from ml_research.forensics.fp4_frontier import (
    FP4LayerAudit,
    audit_mxfp4_safetensors_layers,
    audit_nvfp4_gguf_model,
    unpack_mxfp4_nibbles,
    unpack_nvfp4_superblocks,
)
from ml_research.forensics.gguf_lora_surgery import (
    GGUFSurgerySpec,
    export_qwen4_ablation_suite,
    qwen4_ablation_specs,
    surgical_edit_gguf_lora,
)
from ml_research.forensics.lora_xray import (
    LoRALayerMetric,
    LoRAXRayReport,
    exact_lora_svd,
    sanitize_peft_lora,
    xray_peft_lora,
)

__all__ = [
    "FP4LayerAudit",
    "GGUFSurgerySpec",
    "LoRALayerMetric",
    "LoRAXRayReport",
    "audit_mxfp4_safetensors_layers",
    "audit_nvfp4_gguf_model",
    "exact_lora_svd",
    "export_qwen4_ablation_suite",
    "qwen4_ablation_specs",
    "sanitize_peft_lora",
    "surgical_edit_gguf_lora",
    "unpack_mxfp4_nibbles",
    "unpack_nvfp4_superblocks",
    "xray_peft_lora",
]
