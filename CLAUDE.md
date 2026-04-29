# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

LTX-2-MLX is a native Apple Silicon implementation of Lightricks LTX-2 video generation models using MLX. It supports both **LTX-2.0 (19B)** and **LTX-2.3 (22B)** with automatic version detection. The project enables text-to-video generation on macOS with Apple Silicon (M1/M2/M3/M4).

Key features:
- 6 specialized pipelines for different quality/speed trade-offs
- Sequential model loading to fit within unified memory
- FP16 and low-memory modes for reduced memory usage
- Two-stage pipeline with spatial upscaling for high-resolution output
- Optional audio generation (experimental)
- Support for image conditioning, LoRA, and keyframe interpolation
- Automatic detection of LTX-2.3 (22B) weights when available

## Development Environment

### Prerequisites
- macOS with Apple Silicon (M1/M2/M3/M4)
- Python 3.10+
- ~25GB available RAM (128GB recommended for high resolution)
- ffmpeg: `brew install ffmpeg`
- HuggingFace token (for downloading Gemma 3 weights)

### Dependency Management
The project uses `uv` for package management (recommended) but also supports pip.

**Initial setup with uv:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
```

**With pip:**
```bash
pip install mlx safetensors numpy pillow tqdm einops transformers sentencepiece protobuf
```

## Common Development Tasks

### Downloading Model Weights
Model weights must be downloaded from HuggingFace before running generation. Use the interactive downloader:

```bash
# Interactive download (recommended)
uv run scripts/download_weights.py

# Download specific weights (distilled, spatial upscaler, Gemma 3)
uv run scripts/download_weights.py --weights distilled spatial gemma

# Download everything (≈70GB)
uv run scripts/download_weights.py --weights all
```

Required weights:
- **LTX-2 model**: `ltx-2-19b-distilled.safetensors` (43GB) or `ltx-2.3-22b-distilled.safetensors` (46GB)
- **Gemma 3 12B**: `google/gemma-3-12b-it` (25GB) - requires accepting license on HuggingFace
- **Optional upscalers**: Spatial (`ltx-2-spatial-upscaler-x2-1.0.safetensors`) and temporal (`ltx-2-temporal-upscaler-x2-1.0.safetensors`)

**Note**: Gemma 3 weights require a HuggingFace token with accepted license. Set `HF_TOKEN` environment variable or use `--token` flag with the download script.

### Generating Videos
The main entry point is `scripts/generate.py`:

```bash
# Basic generation with default settings (distilled pipeline)
uv run python scripts/generate.py "A golden retriever running through a meadow"

# Specify pipeline and quality settings
uv run python scripts/generate.py "A rocket launching into space" \
    --pipeline one-stage \
    --height 512 --width 768 \
    --frames 65 --steps 20 \
    --cfg 5.0 --seed 42 \
    --output rocket.mp4

# High-resolution two-stage pipeline
uv run python scripts/generate.py "A waterfall in a tropical forest" \
    --pipeline two-stage \
    --height 768 --width 1024 \
    --steps-stage1 15 --cfg 5.0 \
    --fp16
```

**Key command-line flags:**
- `--pipeline`: `text-to-video` (default), `distilled`, `one-stage`, `two-stage`
- `--height`/`--width`: Must be divisible by 32 (two-stage requires divisible by 64)
- `--frames`: Must satisfy `frames % 8 == 1` (e.g., 17, 33, 65, 97, 121)
- `--steps`: Denoising steps (5-8 for distilled, 25-50 for dev model)
- `--cfg`: Classifier-free guidance scale (3.0-7.0 typical)
- `--fp16`: Reduce memory usage by ~50% (enabled by default)
- `--low-memory`: Aggressive memory optimization for <32GB RAM
- `--no-gemma`: Use dummy embeddings for testing without Gemma weights
- `--spatial-upscaler-weights`: Path to spatial upscaler weights (required for two-stage pipeline)
- `--distilled-lora`: Path to distilled LoRA weights (required for two-stage pipeline)

### Running Tests
The test suite includes unit tests (fast, no weights required) and integration tests (slow, require weights).

```bash
# Run all unit tests (fast, ~2 seconds)
uv run pytest tests/ -m unit -v

# Run specific test file
uv run pytest tests/test_scheduler.py -v

# Run integration tests (requires weights)
uv run pytest tests/ -m integration -v

# Run all tests
uv run pytest tests/ -v
```

**Test markers:**
- `@pytest.mark.unit`: Fast unit tests without external dependencies
- `@pytest.mark.integration`: End-to-end integration tests
- `@pytest.mark.slow`: Tests that take >10 seconds
- `@pytest.mark.requires_weights`: Tests requiring model weights

### Code Quality
The project uses Black and Ruff for code formatting and linting:

```bash
# Format code with Black
uv run black .

# Lint with Ruff
uv run ruff check .

# Auto-fix linting issues
uv run ruff check --fix .
```

Configuration is in `pyproject.toml` with line length 100.

## High-Level Architecture

### Package Structure
```
LTX_2_MLX/
├── model/
│   ├── transformer/     # 19B/22B transformer with 3D RoPE
│   ├── video_vae/       # Video VAE decoder with timestep conditioning
│   ├── audio_vae/       # Audio generation components (experimental)
│   ├── text_encoder/    # Gemma 3 integration and projection layers
│   └── upscaler/        # Spatial and temporal upscalers
├── components/
│   ├── schedulers.py    # Sigma schedules (distilled, LTX2Scheduler)
│   ├── patchifiers.py   # Latent ↔ sequence conversion
│   ├── noisers.py       # Gaussian noise addition
│   └── guiders.py       # CFG implementation
├── conditioning/        # Latent conditioning utilities
├── pipelines/           # 6 specialized generation pipelines
├── loader/              # Weight loading and conversion
└── types.py            # Core data types
```

### Core Components

1. **Transformer (19B/22B parameters)**
   - Velocity prediction formulation: `x0 = latent - sigma * velocity`
   - 48 transformer blocks with 3D RoPE positional encoding
   - Separate video and audio streams with cross-attention
   - AdaLN conditioning on timestep

2. **Video VAE Decoder**
   - Converts 128-channel latents to RGB video
   - Compression ratio: 32× spatial, 8× temporal
   - Timestep conditioning during decode for final denoising

3. **Text Encoder**
   - Two-stage: Gemma 3 12B → projection (3840-dim → 4096-dim)
   - Multi-layer hidden state aggregation
   - Requires ~12GB RAM in FP16

4. **Patchifier**
   - Converts between spatial latent format `(B, C, T, H, W)` and sequence format `(B, T×H×W, C)`

### Pipelines Overview

The project implements 6 pipelines for different use cases:

1. **`text-to-video`** (default): Standard CFG denoising for basic generation (supports audio generation with `--generate-audio`)
2. **`distilled`**: Fast 8-step generation without CFG, optimized for speed
3. **`one-stage`**: Single-stage CFG with full control and adaptive sigma scheduling
4. **`two-stage`**: High-resolution pipeline with spatial upscaling (recommended for 512p+)
5. **`ic_lora`**: Image conditioning LoRA for controlled video-to-video generation
6. **`keyframe_interpolation`**: Generate videos by interpolating between keyframe images

**Pipeline selection guide:**
- **Fast previews**: `--pipeline distilled --height 512 --width 768 --frames 65`
- **High quality**: `--pipeline one-stage --steps 15 --cfg 4.0 --fp16`
- **High resolution**: `--pipeline two-stage --height 768 --width 1024 --steps-stage1 15 --cfg 5.0 --fp16 --spatial-upscaler-weights <path> --distilled-lora <path>`

**Note for two-stage pipeline**: Requires spatial upscaler weights (`ltx-2-spatial-upscaler-x2-1.0.safetensors`) and distilled LoRA weights (`ltx-2-19b-distilled-lora-384.safetensors`). Resolution must be divisible by 64.

### Memory Management

Models are loaded sequentially to fit within unified memory:
1. Load Gemma 3, encode text, unload (~12GB)
2. Load transformer, denoise, unload (~20GB FP16)
3. Load VAE, decode video (~2GB)

**Memory optimization flags:**
- `--fp16`: Reduces memory ~50% (enabled by default)
- `--low-memory`: Aggressive optimization for <32GB RAM
- `--fp8`: Load FP8-quantized weights (smaller download)

**Typical memory requirements:**
- Text-to-Video (480×704, 97 frames): ~28GB (FP32), ~18GB (FP16)
- Two-Stage (960×1408, 97 frames): ~44GB (sequential), ~59GB (parallel)

## Known Limitations

- **Memory intensive**: Requires significant unified memory (≥25GB for basic generation, ≥128GB recommended for high resolution)
- **Apple Silicon only**: MLX framework only supports macOS with Apple Silicon
- **Audio generation**: Experimental, only works with `text-to-video` pipeline, adds ~6GB memory overhead
- **Two-stage pipeline**: Requires separate upscaler and LoRA weights; resolution must be divisible by 64
- **Frame constraints**: Frame count must satisfy `frames % 8 == 1`
- **Gemma 3 license**: Requires accepting license on HuggingFace and providing access token

## Development Workflow

### Adding New Features
1. **Understand the architecture**: Review `docs/ARCHITECTURE.md` for component interactions
2. **Follow existing patterns**: New pipelines should inherit from `pipelines/common.BasePipeline`
3. **Consider memory implications**: Use sequential loading and FP16 where possible
4. **Add tests**: Unit tests for components, integration tests for pipelines

### Debugging Generation Issues
- **Black/dark output**: Likely timestep conditioning issue in VAE decoder
- **Out of memory**: Reduce resolution, use `--fp16`, enable `--low-memory`
- **Poor quality**: Increase steps, use CFG, try different seed
- **Slow generation**: Use distilled pipeline, reduce steps/resolution
- **Audio generation**: Only works with `text-to-video` pipeline; experimental and may require additional memory

### Working with Weights
- Weight files are in `.safetensors` format
- PyTorch → MLX conversion handled by `loader/weight_converter.py`
- LTX-2.3 weights are automatically detected by file name pattern
- Gemma 3 weights must be in `weights/gemma-3-12b/` directory

## References

- **Documentation**: `docs/` directory contains usage guides, pipeline details, and architecture
- **Original PyTorch implementation**: https://github.com/Lightricks/LTX-2
- **MLX framework**: https://github.com/ml-explore/mlx
- **LTX-2 Technical Report**: https://arxiv.org/abs/2601.03233
- **Prompting guide**: https://ltx.video/blog/how-to-prompt-for-ltx-2

## Notes for Claude Code

- **Always check memory constraints**: Generation requires significant RAM, adjust resolution/frames accordingly
- **Use uv for commands**: The project recommends uv for dependency management and script execution
- **Test without weights**: Use `--no-gemma` and `--height 128 --width 128` for quick pipeline validation
- **Respect frame constraints**: Frame count must satisfy `frames % 8 == 1`
- **Divisible dimensions**: Height/width must be divisible by 32 (64 for two-stage pipeline)
- **Apple Silicon only**: The code uses MLX which only runs on Apple Silicon Macs