#!/usr/bin/env python3
"""测试上采样器权重加载和基本功能"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mlx.core as mx
import numpy as np

from LTX_2_MLX.model.upscaler.spatial import SpatialUpscaler, load_spatial_upscaler_weights
from LTX_2_MLX.model.video_vae.simple_encoder import SimpleVideoEncoder, load_vae_encoder_weights

def test_upscaler_loading(upscaler_weights_path):
    """测试上采样器权重加载"""
    print(f"\n=== 测试上采样器权重加载: {upscaler_weights_path} ===")

    if not os.path.exists(upscaler_weights_path):
        print(f"错误: 文件不存在: {upscaler_weights_path}")
        return None

    try:
        # 创建上采样器
        upscaler = SpatialUpscaler()
        print(f"上采样器创建成功")

        # 加载权重
        load_spatial_upscaler_weights(upscaler, upscaler_weights_path)
        print(f"上采样器权重加载完成")

        # 检查参数
        params = dict(upscaler.parameters())
        print(f"上采样器参数数量: {len(params)}")

        # 打印一些参数形状
        print(f"initial_conv_weight形状: {upscaler.initial_conv_weight.shape}")
        print(f"final_conv_weight形状: {upscaler.final_conv_weight.shape}")

        return upscaler

    except Exception as e:
        print(f"上采样器加载错误: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_upscaler_forward(upscaler):
    """测试上采样器前向传播"""
    print(f"\n=== 测试上采样器前向传播 ===")

    # 创建随机输入 (B=1, C=128, F=1, H=36, W=64) - 半分辨率
    batch_size = 1
    channels = 128
    frames = 1
    height = 36  # 576/16 = 36
    width = 64   # 1024/16 = 64

    # 随机输入在[-1, 1]范围内
    x = mx.random.uniform(-1, 1, (batch_size, channels, frames, height, width))
    print(f"输入形状: {x.shape}")
    print(f"输入范围: [{x.min():.3f}, {x.max():.3f}]")

    try:
        # 前向传播
        with mx.stream(mx.cpu):
            y = upscaler(x)
            mx.eval(y)

        print(f"输出形状: {y.shape}")
        print(f"输出范围: [{y.min():.3f}, {y.max():.3f}]")

        # 检查形状是否正确 (应该2倍上采样)
        expected_height = height * 2
        expected_width = width * 2
        if y.shape[3] == expected_height and y.shape[4] == expected_width:
            print(f"上采样形状正确: {height}x{width} -> {y.shape[3]}x{y.shape[4]}")
        else:
            print(f"错误: 上采样形状不正确")
            print(f"期望: {expected_height}x{expected_width}, 实际: {y.shape[3]}x{y.shape[4]}")

        # 检查异常值
        y_np = np.array(y)
        if np.any(np.isnan(y_np)):
            print("错误: 输出包含NaN!")
        if np.any(np.isinf(y_np)):
            print("错误: 输出包含Inf!")

        # 检查极端值
        extreme_threshold = 1000
        extreme_count = np.sum(np.abs(y_np) > extreme_threshold)
        if extreme_count > 0:
            print(f"警告: {extreme_count}个值超过阈值±{extreme_threshold}")

        return y

    except Exception as e:
        print(f"上采样器前向传播错误: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_vae_statistics(vae_weights_path):
    """测试VAE统计信息"""
    print(f"\n=== 测试VAE统计信息: {vae_weights_path} ===")

    if not os.path.exists(vae_weights_path):
        print(f"错误: 文件不存在: {vae_weights_path}")
        return None

    try:
        # 创建编码器
        encoder = SimpleVideoEncoder(compute_dtype=mx.float32)
        print(f"编码器创建成功")

        # 加载权重
        load_vae_encoder_weights(encoder, vae_weights_path)
        print(f"VAE编码器权重加载完成")

        # 检查统计信息
        stats = encoder.per_channel_statistics
        print(f"统计信息加载:")
        print(f"  mean_of_means: {stats.mean_of_means.shape}, 范围: [{stats.mean_of_means.min():.3f}, {stats.mean_of_means.max():.3f}]")
        print(f"  std_of_means: {stats.std_of_means.shape}, 范围: [{stats.std_of_means.min():.3f}, {stats.std_of_means.max():.3f}]")
        print(f"  mean_of_stds: {stats.mean_of_stds.shape}, 范围: [{stats.mean_of_stds.min():.3f}, {stats.mean_of_stds.max():.3f}]")
        print(f"  mean_of_stds_over_std_of_means: {stats.mean_of_stds_over_std_of_means.shape}")
        print(f"  channel: {stats.channel.shape}")

        # 测试normalize/un_normalize
        test_tensor = mx.random.uniform(-1, 1, (1, 128, 1, 36, 64))
        normalized = stats.normalize(test_tensor)
        unnormalized = stats.un_normalize(normalized)

        diff = mx.abs(test_tensor - unnormalized).max()
        print(f"normalize/un_normalize循环测试:")
        print(f"  最大差异: {diff:.6f}")
        if diff < 1e-5:
            print(f"  ✓ 转换可逆")
        else:
            print(f"  ✗ 转换不可逆, 差异: {diff:.6f}")

        return encoder

    except Exception as e:
        print(f"VAE统计信息测试错误: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    if len(sys.argv) < 3:
        print("使用方法: python test_upscaler.py <vae权重路径> <上采样器权重路径>")
        print("示例: python test_upscaler.py weights/ltx-2.3/ltx-2.3-22b-distilled.safetensors weights/ltx-2.3/ltx-2.3-spatial-upscaler-x2-1.1.safetensors")
        sys.exit(1)

    vae_weights_path = sys.argv[1]
    upscaler_weights_path = sys.argv[2]

    # 测试VAE统计信息
    encoder = test_vae_statistics(vae_weights_path)
    if encoder is None:
        print("VAE统计信息测试失败")
        sys.exit(1)

    # 测试上采样器
    upscaler = test_upscaler_loading(upscaler_weights_path)
    if upscaler is None:
        print("上采样器加载测试失败")
        sys.exit(1)

    # 测试上采样器前向传播
    output = test_upscaler_forward(upscaler)

    if output is not None:
        print("\n=== 测试完成 ===")
    else:
        print("\n=== 测试失败 ===")

if __name__ == "__main__":
    main()