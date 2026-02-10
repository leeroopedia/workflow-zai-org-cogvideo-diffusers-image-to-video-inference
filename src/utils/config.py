"""Configuration loading and merging utilities."""

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary containing the configuration values.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        yaml.YAMLError: If the file contains invalid YAML.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    logger.info("Loaded configuration from %s", config_path)
    return config


def merge_config_with_args(
    config: Dict[str, Any], args: argparse.Namespace
) -> Dict[str, Any]:
    """Merge CLI arguments into a configuration dictionary.

    CLI arguments take precedence over config file values.
    Only non-None CLI values override the config.

    Args:
        config: Base configuration dictionary from YAML.
        args: Parsed CLI arguments.

    Returns:
        Merged configuration dictionary.
    """
    merged = dict(config)

    # Map CLI args to config paths
    cli_mapping = {
        "model_path": ("model", "model_path"),
        "dtype": ("model", "dtype"),
        "num_frames": ("generation", "num_frames"),
        "num_inference_steps": ("generation", "num_inference_steps"),
        "guidance_scale": ("generation", "guidance_scale"),
        "num_videos_per_prompt": ("generation", "num_videos_per_prompt"),
        "seed": ("generation", "seed"),
        "fps": ("generation", "fps"),
        "height": ("resolution", "height"),
        "width": ("resolution", "width"),
        "lora_path": ("lora", "path"),
        "output_path": ("output", "path"),
        "cpu_offload_strategy": ("memory", "cpu_offload_strategy"),
    }

    for arg_name, config_path in cli_mapping.items():
        value = getattr(args, arg_name, None)
        if value is not None:
            section, key = config_path
            if section not in merged:
                merged[section] = {}
            merged[section][key] = value

    return merged
