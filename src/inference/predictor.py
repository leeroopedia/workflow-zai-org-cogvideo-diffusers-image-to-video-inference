"""Image-to-Video predictor using CogVideoX pipeline."""

import logging
from pathlib import Path
from typing import List, Optional

import torch
from diffusers import CogVideoXImageToVideoPipeline
from diffusers.utils import export_to_video, load_image
from PIL import Image

from src.models.model_loader import load_i2v_pipeline
from src.utils.resolution import resolve_resolution

logger = logging.getLogger(__name__)


class ImageToVideoPredictor:
    """Generate videos from images using CogVideoX I2V models.

    This class wraps the CogVideoX Image-to-Video pipeline, handling
    model loading, image preparation, video generation, and export.

    Example:
        >>> predictor = ImageToVideoPredictor(model_path="THUDM/CogVideoX-5b-I2V")
        >>> predictor.generate(
        ...     image_path="photo.jpg",
        ...     prompt="The camera slowly zooms in",
        ...     output_path="output.mp4",
        ... )
    """

    def __init__(
        self,
        model_path: str = "THUDM/CogVideoX-5b-I2V",
        dtype: str = "bfloat16",
        lora_path: Optional[str] = None,
        lora_weight_name: str = "pytorch_lora_weights.safetensors",
        lora_adapter_name: str = "test_1",
        lora_scale: float = 1.0,
        cpu_offload_strategy: str = "sequential_cpu_offload",
        enable_vae_slicing: bool = True,
        enable_vae_tiling: bool = True,
    ) -> None:
        """Initialize the predictor and load the model.

        Args:
            model_path: HuggingFace model ID or local path to I2V model.
            dtype: Data type string ("bfloat16" or "float16").
            lora_path: Optional path to LoRA weights directory.
            lora_weight_name: LoRA weights filename.
            lora_adapter_name: Name for the LoRA adapter.
            lora_scale: LoRA weight scale factor.
            cpu_offload_strategy: CPU offload mode.
            enable_vae_slicing: Whether to enable VAE slicing.
            enable_vae_tiling: Whether to enable VAE tiling.
        """
        self.model_path = model_path
        torch_dtype = torch.float16 if dtype == "float16" else torch.bfloat16

        self.pipe: CogVideoXImageToVideoPipeline = load_i2v_pipeline(
            model_path=model_path,
            dtype=torch_dtype,
            lora_path=lora_path,
            lora_weight_name=lora_weight_name,
            lora_adapter_name=lora_adapter_name,
            lora_scale=lora_scale,
            cpu_offload_strategy=cpu_offload_strategy,
            enable_vae_slicing=enable_vae_slicing,
            enable_vae_tiling=enable_vae_tiling,
        )

    def generate(
        self,
        image_path: str,
        prompt: str,
        output_path: str = "./output.mp4",
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_frames: int = 49,
        num_inference_steps: int = 50,
        guidance_scale: float = 6.0,
        num_videos_per_prompt: int = 1,
        seed: int = 42,
        fps: int = 8,
    ) -> str:
        """Generate a video from an image and text prompt.

        Args:
            image_path: Path or URL to the source image.
            prompt: Text prompt describing the desired motion/animation.
            output_path: Where to save the output .mp4 file.
            height: Video height in pixels. None uses the model default.
            width: Video width in pixels. None uses the model default.
            num_frames: Number of frames to generate (49 or 81).
            num_inference_steps: Number of denoising steps.
            guidance_scale: Classifier-free guidance scale.
            num_videos_per_prompt: Number of videos per prompt.
            seed: Random seed for reproducibility.
            fps: Output video frames per second.

        Returns:
            The output file path of the generated video.
        """
        # Resolve resolution
        height, width = resolve_resolution(self.model_path, height, width)
        logger.info("Output resolution: %dx%d", height, width)

        # Load the conditioning image
        logger.info("Loading image from %s", image_path)
        image: Image.Image = load_image(image=image_path)

        # Generate video frames
        logger.info(
            "Generating video: %d frames, %d steps, guidance=%.1f, seed=%d",
            num_frames, num_inference_steps, guidance_scale, seed,
        )
        generator = torch.Generator().manual_seed(seed)

        video_frames: List[Image.Image] = self.pipe(
            prompt=prompt,
            image=image,
            height=height,
            width=width,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            use_dynamic_cfg=True,
            num_videos_per_prompt=num_videos_per_prompt,
            generator=generator,
        ).frames[0]

        # Export to video file
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)

        export_to_video(video_frames, output_path, fps=fps)
        logger.info("Video saved to %s (%d frames at %d fps)", output_path, len(video_frames), fps)

        return output_path
