#!/usr/bin/env python3
"""
Test upscale scaling factor for two-stage pipeline.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mlx.core as mx
import numpy as np

from LTX_2_MLX.model.upscaler.spatial import SpatialUpscaler, load_spatial_upscaler_weights
from LTX_2_MLX.model.video_vae.simple_encoder import SimpleVideoEncoder, load_vae_encoder_weights
from LTX_2_MLX.model.video_vae.simple_decoder import SimpleVideoDecoder, load_vae_decoder_weights

def test_scale_factor(vae_weights_path, upscaler_weights_path, scale_factor=0.5):
    """Test a specific scale factor."""
    print(f"\n=== Testing scale factor {scale_factor} ===")

    # Load models
    encoder = SimpleVideoEncoder(compute_dtype=mx.float32)
    load_vae_encoder_weights(encoder, vae_weights_path)
    stats = encoder.per_channel_statistics

    decoder = SimpleVideoDecoder(compute_dtype=mx.float32)
    load_vae_decoder_weights(decoder, vae_weights_path)

    upscaler = SpatialUpscaler()
    load_spatial_upscaler_weights(upscaler, upscaler_weights_path)

    # Simulate Stage-1 latent (normalized)
    batch_size = 1
    channels = 128
    frames = 1
    height = 36  # 576/16
    width = 64   # 1024/16

    stage1_latent_norm = mx.random.normal(loc=0, scale=1, shape=(batch_size, channels, frames, height, width))

    # Two-stage process
    latent_unnorm = stats.un_normalize(stage1_latent_norm)
    upscaled_unnorm = upscaler(latent_unnorm)

    # Apply scaling
    upscaled_unnorm_scaled = upscaled_unnorm * scale_factor

    # Re-normalize
    upscaled_latent = stats.normalize(upscaled_unnorm_scaled)

    # Decode both stage1 and upscaled
    with mx.stream(mx.cpu):
        decoded_stage1 = decoder(stage1_latent_norm)
        decoded_upscaled = decoder(upscaled_latent)
        mx.eval(decoded_stage1)
        mx.eval(decoded_upscaled)

    # Analyze
    decoded_stage1_np = np.array(decoded_stage1)
    decoded_upscaled_np = np.array(decoded_upscaled)

    print(f"Stage-1 decoded range: [{decoded_stage1_np.min():.3f}, {decoded_stage1_np.max():.3f}]")
    print(f"Upscaled decoded range: [{decoded_upscaled_np.min():.3f}, {decoded_upscaled_np.max():.3f}]")

    # Check if within reasonable range [-1.5, 1.5]
    in_range = (decoded_upscaled_np.min() >= -1.5) and (decoded_upscaled_np.max() <= 1.5)
    print(f"Upscaled in range [-1.5, 1.5]: {'✓' if in_range else '✗'}")

    # Compute statistics
    print(f"Stage-1 mean: {decoded_stage1_np.mean():.3f}, std: {decoded_stage1_np.std():.3f}")
    print(f"Upscaled mean: {decoded_upscaled_np.mean():.3f}, std: {decoded_upscaled_np.std():.3f}")

    return in_range

def main():
    if len(sys.argv) < 3:
        print("Usage: python test_upscale_scaling.py <vae_weights> <upscaler_weights>")
        print("Example: python test_upscale_scaling.py weights/ltx-2.3/ltx-2.3-22b-distilled.safetensors weights/ltx-2.3/ltx-2.3-spatial-upscaler-x2-1.1.safetensors")
        sys.exit(1)

    vae_path = sys.argv[1]
    upscaler_path = sys.argv[2]

    # Test various scale factors
    scale_factors = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
    results = []
    for sf in scale_factors:
        success = test_scale_factor(vae_path, upscaler_path, sf)
        results.append((sf, success))

    print("\n=== Summary ===")
    for sf, success in results:
        status = "✓" if success else "✗"
        print(f"Scale factor {sf}: {status}")

    # Recommend best
    successful = [sf for sf, succ in results if succ]
    if successful:
        print(f"\nRecommended scale factor: {successful[0]}")
    else:
        print("\nNo scale factor produced in-range results.")

if __name__ == "__main__":
    main()