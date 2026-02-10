#!/usr/bin/env python3
"""
Generate a video from an image using CogVideoX Image-to-Video models.

This is the main entry point for the I2V inference workflow. It loads a
CogVideoX I2V model, takes a source image and text prompt, and generates
an animated video.

Usage:
    # Basic usage with default settings
    python scripts/generate.py \\
        --image_path photo.jpg \\
        --prompt "The camera slowly pans across the scene"

    # With custom model and resolution
    python scripts/generate.py \\
        --image_path photo.jpg \\
        --prompt "A gentle breeze moves the leaves" \\
        --model_path THUDM/CogVideoX1.5-5b-I2V \\
        --height 768 --width 1360 \\
        --num_frames 81 --fps 16

    # Using a YAML config file
    python scripts/generate.py \\
        --config config/default.yaml \\
        --image_path photo.jpg \\
        --prompt "Water ripples across the surface"

    # With LoRA weights
    python scripts/generate.py \\
        --image_path photo.jpg \\
        --prompt "A person smiles and waves" \\
        --lora_path ./my_lora_weights/
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path for imports
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.inference.predictor import ImageToVideoPredictor
from src.utils.config import load_config, merge_config_with_args

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Required arguments
    parser.add_argument(
        "--image_path",
        type=str,
        required=True,
        help="Path or URL to the source image to animate",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Text prompt describing the desired motion/animation",
    )

    # Optional: config file
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file (default: config/default.yaml)",
    )

    # Model settings
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="HuggingFace model ID or local path (default: THUDM/CogVideoX-5b-I2V)",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default=None,
        choices=["bfloat16", "float16"],
        help="Data type for model weights (default: bfloat16)",
    )

    # Generation settings
    parser.add_argument("--num_frames", type=int, default=None, help="Number of frames to generate")
    parser.add_argument("--num_inference_steps", type=int, default=None, help="Number of denoising steps")
    parser.add_argument("--guidance_scale", type=float, default=None, help="Classifier-free guidance scale")
    parser.add_argument("--num_videos_per_prompt", type=int, default=None, help="Videos per prompt")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--fps", type=int, default=None, help="Output video frames per second")

    # Resolution
    parser.add_argument("--height", type=int, default=None, help="Output video height")
    parser.add_argument("--width", type=int, default=None, help="Output video width")

    # Memory
    parser.add_argument(
        "--cpu_offload_strategy",
        type=str,
        default=None,
        choices=["sequential_cpu_offload", "model_cpu_offload", "none"],
        help="CPU offload strategy for memory management",
    )

    # LoRA
    parser.add_argument("--lora_path", type=str, default=None, help="Path to LoRA weights directory")

    # Output
    parser.add_argument("--output_path", type=str, default=None, help="Output video file path")

    return parser.parse_args()


def main() -> None:
    """Run image-to-video generation."""
    args = parse_args()

    # Load config (from file or defaults)
    config_path = args.config or str(Path(_project_root) / "config" / "default.yaml")
    config = load_config(config_path)

    # Merge CLI overrides
    config = merge_config_with_args(config, args)

    logger.info("Starting CogVideoX Image-to-Video generation")

    # Initialize predictor
    predictor = ImageToVideoPredictor(
        model_path=config["model"]["model_path"],
        dtype=config["model"]["dtype"],
        lora_path=config["lora"].get("path"),
        lora_weight_name=config["lora"].get("weight_name", "pytorch_lora_weights.safetensors"),
        lora_adapter_name=config["lora"].get("adapter_name", "test_1"),
        lora_scale=config["lora"].get("lora_scale", 1.0),
        cpu_offload_strategy=config["memory"]["cpu_offload_strategy"],
        enable_vae_slicing=config["memory"]["enable_vae_slicing"],
        enable_vae_tiling=config["memory"]["enable_vae_tiling"],
    )

    # Run generation
    output = predictor.generate(
        image_path=args.image_path,
        prompt=args.prompt,
        output_path=config["output"]["path"],
        height=config["resolution"].get("height"),
        width=config["resolution"].get("width"),
        num_frames=config["generation"]["num_frames"],
        num_inference_steps=config["generation"]["num_inference_steps"],
        guidance_scale=config["generation"]["guidance_scale"],
        num_videos_per_prompt=config["generation"]["num_videos_per_prompt"],
        seed=config["generation"]["seed"],
        fps=config["generation"]["fps"],
    )

    logger.info("Generation complete! Output: %s", output)


if __name__ == "__main__":
    main()
