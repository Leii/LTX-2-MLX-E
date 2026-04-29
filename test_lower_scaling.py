#!/usr/bin/env python3
"""
Test lower scaling factors for two-stage pipeline.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mlx.core as mx
import numpy as np

from LTX_2_MLX.model.upscaler.spatial import SpatialUpscaler, load_spatial_upscaler_weights
from LTX_2_MLX.model.video_vae.simple_encoder import SimpleVideoEncoder, load_vae_encoder_weights
from LTX_2_MLX.model.video_vae.simple_decoder import SimpleVideoDecoder, load_vae_decoder_weights

def test_scale_factors(vae_weights_path, upscaler_weights_path, scale_factors):
    """Test multiple scale factors with single model load."""
    print("Loading models...")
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

    # Stage-1 decode for reference
    with mx.stream(mx.cpu):
        decoded_stage1 = decoder(stage1_latent_norm)
        mx.eval(decoded_stage1)
    decoded_stage1_np = np.array(decoded_stage1)
    print(f"\nStage-1 decoded range: [{decoded_stage1_np.min():.3f}, {decoded_stage1_np.max():.3f}]")

    # Unnormalize once
    latent_unnorm = stats.un_normalize(stage1_latent_norm)
    upscaled_unnorm = upscaler(latent_unnorm)
    mx.eval(upscaled_unnorm)

    results = []
    for sf in scale_factors:
        print(f"\n=== Testing scale factor {sf} ===")
        upscaled_unnorm_scaled = upscaled_unnorm * sf
        upscaled_latent = stats.normalize(upscaled_unnorm_scaled)

        with mx.stream(mx.cpu):
            decoded_upscaled = decoder(upscaled_latent)
            mx.eval(decoded_upscaled)

        decoded_upscaled_np = np.array(decoded_upscaled)
        print(f"Upscaled decoded range: [{decoded_upscaled_np.min():.3f}, {decoded_upscaled_np.max():.3f}]")

        in_range = (decoded_upscaled_np.min() >= -1.5) and (decoded_upscaled_np.max() <= 1.5)
        print(f"Upscaled in range [-1.5, 1.5]: {'✓' if in_range else '✗'}")
        results.append((sf, in_range, decoded_upscaled_np.min(), decoded_upscaled_np.max()))

    return results

def main():
    if len(sys.argv) < 3:
        print("Usage: python test_lower_scaling.py <vae_weights> <upscaler_weights>")
        print("Example: python test_lower_scaling.py weights/ltx-2.3/ltx-2.3-22b-distilled.safetensors weights/ltx-2.3/ltx-2.3-spatial-upscaler-x2-1.1.safetensors")
        sys.exit(1)

    vae_path = sys.argv[1]
    upscaler_path = sys.argv[2]

    # Test lower scaling factors
    scale_factors = [0.15, 0.18, 0.2, 0.22, 0.25, 0.28]
    results = test_scale_factors(vae_path, upscaler_path, scale_factors)

    print("\n=== Summary ===")
    for sf, success, min_val, max_val in results:
        status = "✓" if success else "✗"
        print(f"Scale factor {sf}: {status} (range [{min_val:.3f}, {max_val:.3f}])")

    # Recommend best (first successful)
    successful = [(sf, min_val, max_val) for sf, succ, min_val, max_val in results if succ]
    if successful:
        best_sf, best_min, best_max = successful[0]
        print(f"\nRecommended scale factor: {best_sf} (range [{best_min:.3f}, {best_max:.3f}])")
    else:
        print("\nNo scale factor produced in-range results.")
        # Find closest to range
        closest = min(results, key=lambda x: abs(x[2]) + abs(x[3]))
        print(f"Closest: {closest[0]} (range [{closest[2]:.3f}, {closest[3]:.3f}])")

if __name__ == "__main__":
    main()