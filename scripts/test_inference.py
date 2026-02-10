#!/usr/bin/env python3
"""
Verify that the CogVideoX I2V pipeline can be loaded and configured.

This script performs a dry-run check without running full inference,
useful for validating that dependencies are installed and the model
can be downloaded/loaded.

Usage:
    python scripts/test_inference.py --model_path THUDM/CogVideoX-5b-I2V
    python scripts/test_inference.py --model_path THUDM/CogVideoX1.5-5b-I2V
"""

import argparse
import logging
import sys
from pathlib import Path

_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.utils.resolution import get_default_resolution, resolve_resolution

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Run validation checks."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="THUDM/CogVideoX-5b-I2V",
        help="HuggingFace model ID to validate",
    )
    parser.add_argument(
        "--skip_model_load",
        action="store_true",
        help="Skip actually loading the model (only check imports and config)",
    )
    args = parser.parse_args()

    logger.info("=== CogVideoX I2V Pipeline Validation ===")

    # Check 1: Imports
    logger.info("[1/4] Checking imports...")
    try:
        import torch
        from diffusers import CogVideoXDPMScheduler, CogVideoXImageToVideoPipeline
        from diffusers.utils import export_to_video, load_image

        logger.info("  torch: %s (CUDA: %s)", torch.__version__, torch.cuda.is_available())
        import diffusers
        logger.info("  diffusers: %s", diffusers.__version__)
    except ImportError as e:
        logger.error("  Missing dependency: %s", e)
        logger.error("  Run: pip install -r requirements.txt")
        sys.exit(1)

    # Check 2: Resolution mapping
    logger.info("[2/4] Checking resolution mapping...")
    height, width = get_default_resolution(args.model_path)
    logger.info("  Default resolution for %s: %dx%d", args.model_path, height, width)

    # Check 3: Resolution resolution logic
    logger.info("[3/4] Checking resolution override logic...")
    h, w = resolve_resolution(args.model_path, None, None)
    logger.info("  Resolved (None, None) -> %dx%d", h, w)
    h, w = resolve_resolution(args.model_path, 512, 512)
    logger.info("  Resolved (512, 512) -> %dx%d", h, w)

    # Check 4: Model loading (optional)
    if args.skip_model_load:
        logger.info("[4/4] Skipping model load (--skip_model_load)")
    else:
        logger.info("[4/4] Loading pipeline (this may download ~10GB)...")
        try:
            pipe = CogVideoXImageToVideoPipeline.from_pretrained(
                args.model_path, torch_dtype=torch.bfloat16
            )
            logger.info("  Pipeline loaded successfully")
            logger.info("  Components: %s", list(pipe.components.keys()))
            del pipe
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        except Exception as e:
            logger.error("  Failed to load pipeline: %s", e)
            sys.exit(1)

    logger.info("=== All checks passed ===")


if __name__ == "__main__":
    main()
