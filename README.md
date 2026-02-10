# CogVideoX Image-to-Video Inference

> Generate animated videos from static images using CogVideoX I2V models via the HuggingFace Diffusers pipeline.

## Overview

### What is this?

This workflow takes a single image and a text prompt, then generates a video that animates the image according to the prompt. The first frame of the output video closely matches your input image, and subsequent frames follow the motion you describe. It uses the CogVideoX Image-to-Video (I2V) diffusion model under the hood.

### Why use this?

Creating video from a still image normally requires video editing software, motion design skills, or expensive tools. This workflow automates the process: provide an image and describe the motion you want, and the model generates a coherent video clip. It handles all the complexity of the diffusion pipeline, memory optimization, and frame export.

### When to use this?

Use this when you have a static image and want to turn it into a short video clip. The text prompt controls what kind of motion or scene evolution occurs.

**Example use cases:**
- Animate product photos for marketing content
- Create dynamic scenes from illustrations or artwork
- Extend a single photograph into a short video clip
- Generate motion from concept art or storyboard frames

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA support (minimum ~8GB VRAM with CPU offloading)
- ~10GB disk space for model weights (downloaded on first run)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-zai-org-cogvideo-diffusers-image-to-video-inference.git
cd workflow-zai-org-cogvideo-diffusers-image-to-video-inference
pip install -r requirements.txt
```

### Basic Usage

```bash
# Generate a video from an image
python scripts/generate.py \
    --image_path path/to/your/image.jpg \
    --prompt "The camera slowly pans across the scene as leaves rustle"
```

The output video is saved to `./output.mp4` by default.

---

## Project Structure

```
workflow-zai-org-cogvideo-diffusers-image-to-video-inference/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml            # Default generation parameters
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── model_loader.py     # Pipeline loading and configuration
│   ├── inference/
│   │   ├── __init__.py
│   │   └── predictor.py        # Image-to-video generation logic
│   └── utils/
│       ├── __init__.py
│       ├── config.py           # YAML config loading and CLI merging
│       └── resolution.py       # Resolution defaults per model variant
└── scripts/
    ├── generate.py             # Main entry point for generation
    └── test_inference.py       # Pipeline validation/dry-run script
```

**Why this structure?** This is an inference workflow, so the code is organized around the prediction pipeline. `src/models/` handles loading the pretrained model and applying optimizations. `src/inference/` contains the generation logic. `src/utils/` provides configuration and resolution helpers. `scripts/` contains runnable entry points. Configuration lives in `config/` to separate parameters from code.

---

## Configuration

All parameters can be set via the YAML config file, CLI arguments, or both. CLI arguments override config file values.

### Using a Config File

```bash
python scripts/generate.py \
    --config config/default.yaml \
    --image_path photo.jpg \
    --prompt "A gentle breeze moves the trees"
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model_path` | HuggingFace model ID or local path | `THUDM/CogVideoX-5b-I2V` |
| `--image_path` | Path or URL to source image | *(required)* |
| `--prompt` | Text describing desired motion | *(required)* |
| `--num_frames` | Number of output frames (49 or 81) | `49` |
| `--num_inference_steps` | Denoising steps (more = higher quality) | `50` |
| `--guidance_scale` | Prompt adherence vs quality balance | `6.0` |
| `--seed` | Random seed for reproducibility | `42` |
| `--fps` | Output video frame rate | `8` |
| `--height` | Video height (null = model default) | `null` |
| `--width` | Video width (null = model default) | `null` |
| `--output_path` | Output .mp4 file path | `./output.mp4` |
| `--cpu_offload_strategy` | Memory management mode | `sequential_cpu_offload` |
| `--lora_path` | Optional LoRA weights directory | `null` |
| `--dtype` | Model precision (bfloat16 or float16) | `bfloat16` |

---

## Detailed Usage

### Supported Models

| Model | Resolution | Frames | FPS | VRAM (offload) |
|-------|-----------|--------|-----|----------------|
| `THUDM/CogVideoX-5b-I2V` | 480x720 | 49 | 8 | ~8GB |
| `THUDM/CogVideoX1.5-5b-I2V` | 768x1360 | 81 | 16 | ~12GB |

### Step-by-Step Guide

1. **Choose a model**: CogVideoX-5B-I2V for lower resolution/VRAM, CogVideoX1.5-5B-I2V for higher quality.

2. **Prepare your image**: The image should match the target aspect ratio. CogVideoX-5B-I2V expects landscape-ish images (720x480). CogVideoX1.5 supports custom resolutions.

3. **Write a motion prompt**: Describe the motion you want, not the static content. Good: "The water ripples gently." Bad: "A lake surrounded by mountains."

4. **Run generation**:
   ```bash
   python scripts/generate.py \
       --image_path scene.jpg \
       --prompt "Clouds drift slowly across the sky" \
       --model_path THUDM/CogVideoX-5b-I2V \
       --output_path ./result.mp4
   ```

5. **Adjust parameters**: Increase `--num_inference_steps` for better quality, adjust `--guidance_scale` to control prompt adherence.

### Advanced Options

**Custom resolution (CogVideoX1.5 only):**
```bash
python scripts/generate.py \
    --image_path photo.jpg \
    --prompt "A bird takes flight" \
    --model_path THUDM/CogVideoX1.5-5b-I2V \
    --height 768 --width 1360 --num_frames 81 --fps 16
```

**With LoRA fine-tuned weights:**
```bash
python scripts/generate.py \
    --image_path photo.jpg \
    --prompt "A person smiles" \
    --lora_path ./my_lora_weights/
```

**Lower VRAM usage (slower):**
```bash
python scripts/generate.py \
    --image_path photo.jpg \
    --prompt "Leaves fall from the tree" \
    --cpu_offload_strategy sequential_cpu_offload
```

**Higher speed with more VRAM:**
```bash
python scripts/generate.py \
    --image_path photo.jpg \
    --prompt "Waves crash on the shore" \
    --cpu_offload_strategy model_cpu_offload
```

### Validate Installation

Run the validation script to check that all dependencies are installed and the pipeline can be loaded:

```bash
# Quick check (imports and config only)
python scripts/test_inference.py --skip_model_load

# Full check (downloads and loads the model)
python scripts/test_inference.py --model_path THUDM/CogVideoX-5b-I2V
```

---

## References

- [CogVideo GitHub Repository](https://github.com/THUDM/CogVideo) - Original implementation
- [HuggingFace Diffusers Documentation](https://huggingface.co/docs/diffusers) - Pipeline framework
- [CogVideoX-5b-I2V Model Card](https://huggingface.co/THUDM/CogVideoX-5b-I2V) - Model weights and details
- [CogVideoX1.5-5b-I2V Model Card](https://huggingface.co/THUDM/CogVideoX1.5-5b-I2V) - Higher resolution variant

---

## License

This project follows the license of the original [CogVideo repository](https://github.com/THUDM/CogVideo). The CogVideoX model weights are subject to the [CogVideoX LICENSE](https://huggingface.co/THUDM/CogVideoX-5b-I2V/blob/main/LICENSE).
