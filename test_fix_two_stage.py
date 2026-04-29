#!/usr/bin/env python3
"""
测试两阶段生成修复方案
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mlx.core as mx
import numpy as np

from LTX_2_MLX.model.upscaler.spatial import SpatialUpscaler, load_spatial_upscaler_weights
from LTX_2_MLX.model.video_vae.simple_encoder import SimpleVideoEncoder, load_vae_encoder_weights
from LTX_2_MLX.model.video_vae.simple_decoder import SimpleVideoDecoder, load_vae_decoder_weights
from LTX_2_MLX.pipelines.keyframe_interpolation import KeyframeInterpolationConfig

def test_fix_clipping(vae_weights_path, upscaler_weights_path, clip_range=5.0):
    """测试裁剪修复方案"""
    print(f"\n=== 测试裁剪修复方案 (clip_range=±{clip_range}) ===")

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

    # 创建归一化的潜在表示
    stage1_latent_norm = mx.random.normal(loc=0, scale=1, shape=(batch_size, channels, frames, height, width))

    print(f"Stage-1潜在表示范围: [{stage1_latent_norm.min():.3f}, {stage1_latent_norm.max():.3f}]")

    # 模拟两阶段流程
    latent_unnorm = stats.un_normalize(stage1_latent_norm)
    upscaled_unnorm = upscaler(latent_unnorm)

    # 应用裁剪修复
    upscaled_unnorm_clipped = mx.clip(upscaled_unnorm, -clip_range, clip_range)

    upscaled_latent = stats.normalize(upscaled_unnorm_clipped)

    # 解码测试
    with mx.stream(mx.cpu):
        decoded_stage1 = decoder(stage1_latent_norm)
        decoded_upscaled = decoder(upscaled_latent)
        mx.eval(decoded_stage1)
        mx.eval(decoded_upscaled)

    # 分析结果
    decoded_stage1_np = np.array(decoded_stage1)
    decoded_upscaled_np = np.array(decoded_upscaled)

    print(f"Stage-1解码范围: [{decoded_stage1_np.min():.3f}, {decoded_stage1_np.max():.3f}]")
    print(f"上采样后解码范围: [{decoded_upscaled_np.min():.3f}, {decoded_upscaled_np.max():.3f}]")

    # 检查是否在[-1, 1]范围内
    in_range_stage1 = (decoded_stage1_np.min() >= -1.5) and (decoded_stage1_np.max() <= 1.5)
    in_range_upscaled = (decoded_upscaled_np.min() >= -1.5) and (decoded_upscaled_np.max() <= 1.5)

    print(f"Stage-1解码范围正常: {'✓' if in_range_stage1 else '✗'}")
    print(f"上采样后解码范围正常: {'✓' if in_range_upscaled else '✗'}")

    return in_range_upscaled

def test_fix_rescaling(vae_weights_path, upscaler_weights_path, scale_factor=0.5):
    """测试缩放修复方案"""
    print(f"\n=== 测试缩放修复方案 (scale_factor={scale_factor}) ===")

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

    # 模拟两阶段流程
    latent_unnorm = stats.un_normalize(stage1_latent_norm)
    upscaled_unnorm = upscaler(latent_unnorm)

    # 应用缩放修复（在归一化前缩放）
    upscaled_unnorm_scaled = upscaled_unnorm * scale_factor

    upscaled_latent = stats.normalize(upscaled_unnorm_scaled)

    # 解码测试
    with mx.stream(mx.cpu):
        decoded_stage1 = decoder(stage1_latent_norm)
        decoded_upscaled = decoder(upscaled_latent)
        mx.eval(decoded_stage1)
        mx.eval(decoded_upscaled)

    # 分析结果
    decoded_stage1_np = np.array(decoded_stage1)
    decoded_upscaled_np = np.array(decoded_upscaled)

    print(f"Stage-1解码范围: [{decoded_stage1_np.min():.3f}, {decoded_stage1_np.max():.3f}]")
    print(f"上采样后解码范围: [{decoded_upscaled_np.min():.3f}, {decoded_upscaled_np.max():.3f}]")

    in_range_upscaled = (decoded_upscaled_np.min() >= -1.5) and (decoded_upscaled_np.max() <= 1.5)
    print(f"上采样后解码范围正常: {'✓' if in_range_upscaled else '✗'}")

    return in_range_upscaled

def test_fix_statistics_adjustment(vae_weights_path, upscaler_weights_path, epsilon=1e-6):
    """测试统计量调整修复方案"""
    print(f"\n=== 测试统计量调整修复方案 (epsilon={epsilon}) ===")

    # 加载模型
    encoder = SimpleVideoEncoder(compute_dtype=mx.float32)
    load_vae_encoder_weights(encoder, vae_weights_path)
    stats = encoder.per_channel_statistics

    # 创建修改版的normalize函数
    def normalize_with_epsilon(x):
        std = stats.std_of_means.reshape(1, -1, 1, 1, 1)
        mean = stats.mean_of_means.reshape(1, -1, 1, 1, 1)
        # 添加epsilon防止除零
        std = mx.maximum(std, epsilon)
        return (x - mean) / std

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

    # 模拟两阶段流程
    latent_unnorm = stats.un_normalize(stage1_latent_norm)
    upscaled_unnorm = upscaler(latent_unnorm)

    # 使用修改版的normalize
    upscaled_latent = normalize_with_epsilon(upscaled_unnorm)

    # 解码测试
    with mx.stream(mx.cpu):
        decoded_stage1 = decoder(stage1_latent_norm)
        decoded_upscaled = decoder(upscaled_latent)
        mx.eval(decoded_stage1)
        mx.eval(decoded_upscaled)

    # 分析结果
    decoded_stage1_np = np.array(decoded_stage1)
    decoded_upscaled_np = np.array(decoded_upscaled)

    print(f"Stage-1解码范围: [{decoded_stage1_np.min():.3f}, {decoded_stage1_np.max():.3f}]")
    print(f"上采样后解码范围: [{decoded_upscaled_np.min():.3f}, {decoded_upscaled_np.max():.3f}]")

    in_range_upscaled = (decoded_upscaled_np.min() >= -1.5) and (decoded_upscaled_np.max() <= 1.5)
    print(f"上采样后解码范围正常: {'✓' if in_range_upscaled else '✗'}")

    return in_range_upscaled

def main():
    if len(sys.argv) < 3:
        print("使用方法: python test_fix_two_stage.py <vae权重路径> <上采样器权重路径>")
        print("示例: python test_fix_two_stage.py weights/ltx-2.3/ltx-2.3-22b-distilled.safetensors weights/ltx-2.3/ltx-2.3-spatial-upscaler-x2-1.1.safetensors")
        sys.exit(1)

    vae_weights_path = sys.argv[1]
    upscaler_weights_path = sys.argv[2]

    print("=" * 60)
    print("两阶段生成修复方案测试")
    print("=" * 60)

    # 测试各种修复方案
    results = []

    # 方案1: 裁剪修复
    results.append(("裁剪(±5.0)", test_fix_clipping(vae_weights_path, upscaler_weights_path, 5.0)))
    results.append(("裁剪(±3.0)", test_fix_clipping(vae_weights_path, upscaler_weights_path, 3.0)))
    results.append(("裁剪(±2.0)", test_fix_clipping(vae_weights_path, upscaler_weights_path, 2.0)))

    # 方案2: 缩放修复
    results.append(("缩放(0.5)", test_fix_rescaling(vae_weights_path, upscaler_weights_path, 0.5)))
    results.append(("缩放(0.7)", test_fix_rescaling(vae_weights_path, upscaler_weights_path, 0.7)))
    results.append(("缩放(0.3)", test_fix_rescaling(vae_weights_path, upscaler_weights_path, 0.3)))

    # 方案3: 统计量调整
    results.append(("统计量(ε=1e-6)", test_fix_statistics_adjustment(vae_weights_path, upscaler_weights_path, 1e-6)))

    print(f"\n=== 修复方案总结 ===")
    for name, success in results:
        status = "✓ 成功" if success else "✗ 失败"
        print(f"{name}: {status}")

    # 推荐最佳方案
    successful_fixes = [name for name, success in results if success]
    if successful_fixes:
        print(f"\n推荐方案: {successful_fixes[0]}")
        print("建议修改 keyframe_interpolation.py 中的两阶段流程")
    else:
        print("\n所有修复方案均失败，需要进一步调查")

if __name__ == "__main__":
    main()