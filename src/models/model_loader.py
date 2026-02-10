"""Model loading utilities for the CogVideoX Image-to-Video pipeline."""

import logging
from typing import Optional

import torch
from diffusers import CogVideoXDPMScheduler, CogVideoXImageToVideoPipeline

logger = logging.getLogger(__name__)


def load_i2v_pipeline(
    model_path: str,
    dtype: torch.dtype = torch.bfloat16,
    lora_path: Optional[str] = None,
    lora_weight_name: str = "pytorch_lora_weights.safetensors",
    lora_adapter_name: str = "test_1",
    lora_scale: float = 1.0,
    cpu_offload_strategy: str = "sequential_cpu_offload",
    enable_vae_slicing: bool = True,
    enable_vae_tiling: bool = True,
) -> CogVideoXImageToVideoPipeline:
    """Load and configure the CogVideoX Image-to-Video pipeline.

    This function handles the full pipeline setup:
    1. Load pretrained I2V pipeline from HuggingFace
    2. Optionally load and fuse LoRA weights
    3. Configure the DPM scheduler with trailing timestep spacing
    4. Apply memory optimizations (CPU offload, VAE slicing/tiling)

    Args:
        model_path: HuggingFace model ID (e.g., "THUDM/CogVideoX-5b-I2V")
            or local path to a pretrained model directory.
        dtype: Torch dtype for model weights. Default is bfloat16.
        lora_path: Optional path to LoRA weights directory.
        lora_weight_name: Filename of the LoRA weights file.
        lora_adapter_name: Name for the LoRA adapter.
        lora_scale: Scale factor for LoRA weights when fusing.
        cpu_offload_strategy: One of "sequential_cpu_offload" (lowest VRAM),
            "model_cpu_offload" (faster), or "none" (no offloading).
        enable_vae_slicing: Enable VAE slicing for memory efficiency.
        enable_vae_tiling: Enable VAE tiling for memory efficiency.

    Returns:
        Configured CogVideoXImageToVideoPipeline ready for inference.
    """
    logger.info("Loading CogVideoX I2V pipeline from %s", model_path)
    pipe = CogVideoXImageToVideoPipeline.from_pretrained(
        model_path, torch_dtype=dtype
    )

    # Load LoRA weights if provided
    if lora_path:
        logger.info("Loading LoRA weights from %s", lora_path)
        pipe.load_lora_weights(
            lora_path,
            weight_name=lora_weight_name,
            adapter_name=lora_adapter_name,
        )
        pipe.fuse_lora(components=["transformer"], lora_scale=lora_scale)
        logger.info("LoRA weights fused with scale %.2f", lora_scale)

    # Configure scheduler - DPM with trailing timestep spacing is recommended for I2V
    pipe.scheduler = CogVideoXDPMScheduler.from_config(
        pipe.scheduler.config, timestep_spacing="trailing"
    )
    logger.info("Scheduler set to CogVideoXDPMScheduler (trailing)")

    # Apply memory optimizations
    if cpu_offload_strategy == "sequential_cpu_offload":
        pipe.enable_sequential_cpu_offload()
        logger.info("Enabled sequential CPU offload (lowest VRAM usage)")
    elif cpu_offload_strategy == "model_cpu_offload":
        pipe.enable_model_cpu_offload()
        logger.info("Enabled model CPU offload (balanced speed/VRAM)")
    else:
        pipe.to("cuda")
        logger.info("Pipeline loaded fully on GPU (no CPU offload)")

    if enable_vae_slicing:
        pipe.vae.enable_slicing()
    if enable_vae_tiling:
        pipe.vae.enable_tiling()

    logger.info("Pipeline ready for inference")
    return pipe
