#!/usr/bin/env python3
"""
快速测试裁剪修复方案
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mlx.core as mx
import numpy as np

from LTX_2_MLX.model.upscaler.spatial import SpatialUpscaler, load_spatial_upscaler_weights
from LTX_2_MLX.model.video_vae.simple_encoder import SimpleVideoEncoder, load_vae_encoder_weights

def test_clip_fix(vae_weights_path, upscaler_weights_path, clip_range):
    """测试不同裁剪范围"""
    print(f"\n测试裁剪范围: ±{clip_range}")

    # 加载模型
    encoder = SimpleVideoEncoder(compute_dtype=mx.float32)
    load_vae_encoder_weights(encoder, vae_weights_path)
    stats = encoder.per_channel_statistics

    upscaler = SpatialUpscaler()
    load_spatial_upscaler_weights(upscaler, upscaler_weights_path)

    # 模拟Stage-1潜在表示
    batch_size = 1
    channels = 128
    frames = 1
    height = 36
    width = 64

    stage1_latent_norm = mx.random.normal(loc=0, scale=1, shape=(batch_size, channels, frames, height, width))

    # 两阶段流程
    latent_unnorm = stats.un_normalize(stage1_latent_norm)
    upscaled_unnorm = upscaler(latent_unnorm)

    # 应用裁剪
    upscaled_unnorm_clipped = mx.clip(upscaled_unnorm, -clip_range, clip_range)

    upscaled_latent = stats.normalize(upscaled_unnorm_clipped)

    # 分析数值
    upscaled_np = np.array(upscaled_unnorm)
    clipped_np = np.array(upscaled_unnorm_clipped)
    latent_np = np.array(upscaled_latent)

    print(f"  上采样原始范围: [{upscaled_np.min():.3f}, {upscaled_np.max():.3f}]")
    print(f"  裁剪后范围: [{clipped_np.min():.3f}, {clipped_np.max():.3f}]")
    print(f"  重新归一化后范围: [{latent_np.min():.3f}, {latent_np.max():.3f}]")
    print(f"  重新归一化后标准差: {latent_np.std():.3f}")

    # 检查重新归一化后是否接近标准正态分布
    mean_abs = np.abs(latent_np.mean())
    std_dev = latent_np.std()

    # 理想情况下，均值接近0，标准差接近1
    in_range = (mean_abs < 0.5) and (0.5 < std_dev < 2.0)
    print(f"  统计量正常: {'✓' if in_range else '✗'} (均值={mean_abs:.3f}, 标准差={std_dev:.3f})")

    return in_range, std_dev

def main():
    if len(sys.argv) < 3:
        print("使用方法: python quick_test_fix.py <vae权重路径> <上采样器权重路径>")
        sys.exit(1)

    vae_weights_path = sys.argv[1]
    upscaler_weights_path = sys.argv[2]

    print("快速测试裁剪修复方案")
    print("=" * 50)

    test_ranges = [10.0, 5.0, 3.0, 2.0, 1.0]
    results = []

    for clip_range in test_ranges:
        success, std_dev = test_clip_fix(vae_weights_path, upscaler_weights_path, clip_range)
        results.append((clip_range, success, std_dev))

    print(f"\n=== 结果总结 ===")
    for clip_range, success, std_dev in results:
        status = "✓" if success else "✗"
        print(f"裁剪±{clip_range}: {status} (标准差={std_dev:.3f})")

    # 推荐最佳范围
    valid = [(r, s) for r, s, _ in results if s]
    if valid:
        best_range = min(valid, key=lambda x: x[0])[0]  # 选择最小的有效范围
        print(f"\n推荐裁剪范围: ±{best_range}")
        print("在keyframe_interpolation.py中修改:")
        print(f"  upscaled_unnorm = mx.clip(upscaled_unnorm, -{best_range}, {best_range})")
    else:
        print("\n没有找到有效的裁剪范围，需要其他修复方案")

if __name__ == "__main__":
    main()