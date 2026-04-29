#!/usr/bin/env python3
"""
测试缩放修复方案
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mlx.core as mx
import numpy as np

from LTX_2_MLX.model.upscaler.spatial import SpatialUpscaler, load_spatial_upscaler_weights
from LTX_2_MLX.model.video_vae.simple_encoder import SimpleVideoEncoder, load_vae_encoder_weights
from LTX_2_MLX.model.video_vae.simple_decoder import SimpleVideoDecoder, load_vae_decoder_weights

def test_scale_factors(vae_weights_path, upscaler_weights_path):
    """测试不同缩放因子"""
    print("测试缩放修复方案")

    # 加载模型
    encoder = SimpleVideoEncoder(compute_dtype=mx.float32)
    load_vae_encoder_weights(encoder, vae_weights_path)
    stats = encoder.per_channel_statistics

    decoder = SimpleVideoDecoder(compute_dtype=mx.float32)
    load_vae_decoder_weights(decoder, vae_weights_path)

    upscaler = SpatialUpscaler()
    load_spatial_upscaler_weights(upscaler, upscaler_weights_path)

    # 模拟Stage-1潜在表示
    batch_size = 1
    channels = 128
    frames = 1
    height = 36
    width = 64

    stage1_latent_norm = mx.random.normal(loc=0, scale=1, shape=(batch_size, channels, frames, height, width))

    # 标准两阶段流程
    latent_unnorm = stats.un_normalize(stage1_latent_norm)
    upscaled_unnorm = upscaler(latent_unnorm)
    upscaled_latent = stats.normalize(upscaled_unnorm)

    print(f"原始重新归一化后标准差: {np.array(upscaled_latent).std():.3f}")

    # 测试不同缩放因子
    scale_factors = [1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2]
    results = []

    for scale in scale_factors:
        upscaled_latent_scaled = upscaled_latent * scale

        # 解码测试
        with mx.stream(mx.cpu):
            decoded = decoder(upscaled_latent_scaled)
            mx.eval(decoded)

        decoded_np = np.array(decoded)
        min_val = decoded_np.min()
        max_val = decoded_np.max()
        std_dev = decoded_np.std()

        in_range = (min_val >= -1.5) and (max_val <= 1.5)
        results.append((scale, min_val, max_val, std_dev, in_range))

        print(f"缩放因子 {scale:.1f}: 解码范围 [{min_val:.3f}, {max_val:.3f}], 标准差={std_dev:.3f}, 正常: {'✓' if in_range else '✗'}")

    # 找到最佳缩放因子
    valid = [(s, min_v, max_v) for s, min_v, max_v, std, ok in results if ok]
    if valid:
        # 选择范围最接近[-1, 1]的
        def range_score(min_v, max_v):
            return abs(min_v + 1) + abs(max_v - 1)

        best = min(valid, key=lambda x: range_score(x[1], x[2]))
        print(f"\n推荐缩放因子: {best[0]:.2f}")
        print(f"解码范围: [{best[1]:.3f}, {best[2]:.3f}]")
        return best[0]
    else:
        print("\n没有找到有效的缩放因子")
        return None

def main():
    if len(sys.argv) < 3:
        print("使用方法: python test_scale_fix.py <vae权重路径> <上采样器权重路径>")
        sys.exit(1)

    vae_weights_path = sys.argv[1]
    upscaler_weights_path = sys.argv[2]

    best_scale = test_scale_factors(vae_weights_path, upscaler_weights_path)

    if best_scale:
        print(f"\n在keyframe_interpolation.py中添加:")
        print(f"  upscaled_latent = upscaled_latent * {best_scale:.2f}")

if __name__ == "__main__":
    main()