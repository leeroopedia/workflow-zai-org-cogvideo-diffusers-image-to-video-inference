"""Resolution utilities for CogVideoX model variants."""

import logging
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

# Recommended (height, width) for each I2V model variant
RESOLUTION_MAP = {
    "cogvideox1.5-5b-i2v": (768, 1360),
    "cogvideox-5b-i2v": (480, 720),
}


def get_default_resolution(model_path: str) -> Tuple[int, int]:
    """Get the default resolution for a CogVideoX I2V model variant.

    Args:
        model_path: HuggingFace model ID or local path. The model name is
            extracted from the last path component.

    Returns:
        Tuple of (height, width) for the model variant.

    Raises:
        ValueError: If the model variant is not recognized.
    """
    model_name = model_path.rstrip("/").split("/")[-1].lower()

    if model_name in RESOLUTION_MAP:
        return RESOLUTION_MAP[model_name]

    # Try partial matching for local paths
    for key, resolution in RESOLUTION_MAP.items():
        if key in model_name:
            return resolution

    raise ValueError(
        f"Unknown model variant '{model_name}'. "
        f"Supported I2V models: {list(RESOLUTION_MAP.keys())}"
    )


def resolve_resolution(
    model_path: str,
    height: Optional[int] = None,
    width: Optional[int] = None,
) -> Tuple[int, int]:
    """Resolve the output resolution, using defaults if not specified.

    For CogVideoX1.5-5B-I2V, custom resolutions are supported.
    For CogVideoX-5B-I2V, only the fixed 480x720 resolution works.

    Args:
        model_path: HuggingFace model ID or local path.
        height: User-specified height, or None for default.
        width: User-specified width, or None for default.

    Returns:
        Tuple of (height, width) to use for generation.
    """
    default_h, default_w = get_default_resolution(model_path)

    if height is None or width is None:
        logger.info(
            "Using default resolution %dx%d for %s",
            default_h, default_w, model_path,
        )
        return default_h, default_w

    if (height, width) != (default_h, default_w):
        model_name = model_path.rstrip("/").split("/")[-1].lower()
        if "1.5" in model_name:
            logger.warning(
                "Custom resolution %dx%d specified. Default for %s is %dx%d.",
                height, width, model_name, default_h, default_w,
            )
        else:
            logger.warning(
                "%s does not support custom resolution. "
                "Using default %dx%d instead of requested %dx%d.",
                model_name, default_h, default_w, height, width,
            )
            return default_h, default_w

    return height, width
