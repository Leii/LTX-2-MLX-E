#!/usr/bin/env python3
"""
Test the effect of scaling factor on decoded range.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mlx.core as mx
import numpy as np

from LTX_2_MLX.model.upscaler.spatial import SpatialUpscaler, load_spatial_upscaler_weights
from LTX_2_MLX.model.video_vae.simple_encoder import SimpleVideoEncoder, load_vae_encoder_weights
from LTX_2_MLX.model.video_vae.simple_decoder import SimpleVideoDecoder, load_vae_decoder_weights

def main():
    if len(sys.argv) < 3:
        print("Usage: python test_scaling_effect.py <vae> <upscaler>")
        sys.exit(1)

    vae_path = sys.argv[1]
    upscaler_path = sys.argv[2]

    # Load models
    encoder = SimpleVideoEncoder(compute_dtype=mx.float32)
    load_vae_encoder_weights(encoder, vae_path)
    stats = encoder.per_channel_statistics

    decoder = SimpleVideoDecoder(compute_dtype=mx.float32)
    load_vae_decoder_weights(decoder, vae_path)

    upscaler = SpatialUpscaler()
    load_spatial_upscaler_weights(upscaler, upscaler_path)

    # Simulate Stage-1 latent (normalized)
    batch_size = 1
    channels = 128
    frames = 1
    height = 36  # 576/16
    width = 64   # 1024/16

    stage1_latent_norm = mx.random.normal(loc=0, scale=1, shape=(batch_size, channels, frames, height, width))

    print("Stage-1 latent range:", stage1_latent_norm.min(), stage1_latent_norm.max())

    # Two-stage process without scaling
    latent_unnorm = stats.un_normalize(stage1_latent_norm)
    upscaled_unnorm = upscaler(latent_unnorm)
    mx.eval(upscaled_unnorm)
    upscaled_latent = stats.normalize(upscaled_unnorm)
    mx.eval(upscaled_latent)

    print("Upscaled latent range (no scaling):", upscaled_latent.min(), upscaled_latent.max())
    print("Upscaled latent std (no scaling):", mx.std(upscaled_latent))

    # Decode
    with mx.stream(mx.cpu):
        decoded_stage1 = decoder(stage1_latent_norm)
        decoded_upscaled = decoder(upscaled_latent)
        mx.eval(decoded_stage1)
        mx.eval(decoded_upscaled)

    decoded_stage1_np = np.array(decoded_stage1)
    decoded_upscaled_np = np.array(decoded_upscaled)

    print("\nWithout scaling:")
    print(f"Stage-1 decoded range: [{decoded_stage1_np.min():.3f}, {decoded_stage1_np.max():.3f}]")
    print(f"Upscaled decoded range: [{decoded_upscaled_np.min():.3f}, {decoded_upscaled_np.max():.3f}]")

    # Now with scaling factor 0.5
    scale_factor = 0.5
    latent_unnorm2 = stats.un_normalize(stage1_latent_norm)
    upscaled_unnorm2 = upscaler(latent_unnorm2)
    upscaled_unnorm2 = upscaled_unnorm2 * scale_factor
    mx.eval(upscaled_unnorm2)
    upscaled_latent2 = stats.normalize(upscaled_unnorm2)
    mx.eval(upscaled_latent2)

    print(f"\nWith scaling factor {scale_factor}:")
    print("Upscaled latent range:", upscaled_latent2.min(), upscaled_latent2.max())
    print("Upscaled latent std:", mx.std(upscaled_latent2))

    with mx.stream(mx.cpu):
        decoded_upscaled2 = decoder(upscaled_latent2)
        mx.eval(decoded_upscaled2)

    decoded_upscaled2_np = np.array(decoded_upscaled2)
    print(f"Upscaled decoded range: [{decoded_upscaled2_np.min():.3f}, {decoded_upscaled2_np.max():.3f}]")

    # Check if within [-1.5, 1.5]
    in_range = (decoded_upscaled2_np.min() >= -1.5) and (decoded_upscaled2_np.max() <= 1.5)
    print(f"In range [-1.5, 1.5]: {in_range}")

    # Also test scaling factor 0.6
    scale_factor = 0.6
    upscaled_unnorm3 = upscaler(latent_unnorm2)  # recompute
    upscaled_unnorm3 = upscaled_unnorm3 * scale_factor
    mx.eval(upscaled_unnorm3)
    upscaled_latent3 = stats.normalize(upscaled_unnorm3)
    mx.eval(upscaled_latent3)

    with mx.stream(mx.cpu):
        decoded_upscaled3 = decoder(upscaled_latent3)
        mx.eval(decoded_upscaled3)

    decoded_upscaled3_np = np.array(decoded_upscaled3)
    print(f"\nWith scaling factor {scale_factor}:")
    print(f"Upscaled decoded range: [{decoded_upscaled3_np.min():.3f}, {decoded_upscaled3_np.max():.3f}]")
    in_range = (decoded_upscaled3_np.min() >= -1.5) and (decoded_upscaled3_np.max() <= 1.5)
    print(f"In range [-1.5, 1.5]: {in_range}")

if __name__ == "__main__":
    main()