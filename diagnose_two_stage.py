#!/usr/bin/env python3
"""
诊断两阶段生成中的统计量一致性和上采样器输出范围问题
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mlx.core as mx
import numpy as np

from LTX_2_MLX.model.upscaler.spatial import SpatialUpscaler, load_spatial_upscaler_weights
from LTX_2_MLX.model.video_vae.simple_encoder import SimpleVideoEncoder, load_vae_encoder_weights
from LTX_2_MLX.model.video_vae.simple_decoder import SimpleVideoDecoder, load_vae_decoder_weights
from LTX_2_MLX.model.video_vae.ops import PerChannelStatistics

def print_stats(tensor, name):
    """打印张量统计信息"""
    np_tensor = np.array(tensor)
    print(f"{name}:")
    print(f"  形状: {tensor.shape}")
    print(f"  范围: [{np_tensor.min():.6f}, {np_tensor.max():.6f}]")
    print(f"  均值: {np_tensor.mean():.6f}, 标准差: {np_tensor.std():.6f}")
    print(f"  NaN: {np.any(np.isnan(np_tensor))}, Inf: {np.any(np.isinf(np_tensor))}")
    return np_tensor

def test_statistics_consistency(vae_weights_path):
    """测试统计量一致性"""
    print(f"\n=== 测试统计量一致性 ===")

    if not os.path.exists(vae_weights_path):
        print(f"错误: 文件不存在: {vae_weights_path}")
        return None

    try:
        # 创建编码器并加载权重
        encoder = SimpleVideoEncoder(compute_dtype=mx.float32)
        load_vae_encoder_weights(encoder, vae_weights_path)
        print(f"编码器加载成功")

        # 获取统计量
        stats = encoder.per_channel_statistics
        print(f"统计量信息:")
        print(f"  mean_of_means: {stats.mean_of_means.shape}")
        print(f"  std_of_means: {stats.std_of_means.shape}")

        # 测试1: normalize/un_normalize循环精度
        print(f"\n测试1: normalize/un_normalize循环精度")
        test_tensor = mx.random.uniform(-1, 1, (1, 128, 1, 36, 64))
        np_test = print_stats(test_tensor, "原始张量")

        normalized = stats.normalize(test_tensor)
        np_norm = print_stats(normalized, "归一化后")

        unnormalized = stats.un_normalize(normalized)
        np_unnorm = print_stats(unnormalized, "反归一化后")

        diff = mx.abs(test_tensor - unnormalized).max()
        print(f"循环差异: {diff:.10f}")
        if diff < 1e-5:
            print("  ✓ 转换可逆")
        else:
            print(f"  ✗ 转换不可逆, 差异: {diff:.10f}")

        # 测试2: 统计量数值范围检查
        print(f"\n测试2: 统计量数值检查")
        print(f"  mean_of_means范围: [{stats.mean_of_means.min():.6f}, {stats.mean_of_means.max():.6f}]")
        print(f"  std_of_means范围: [{stats.std_of_means.min():.6f}, {stats.std_of_means.max():.6f}]")

        # 检查std_of_means是否接近零（会导致除零）
        zero_std_mask = mx.abs(stats.std_of_means) < 1e-6
        zero_std_count = zero_std_mask.sum()
        if zero_std_count > 0:
            print(f"  ⚠️ 警告: {zero_std_count}个通道的std_of_means接近零 (<1e-6)")
            print(f"    这些通道的索引: {np.where(np.array(zero_std_mask))[0].tolist()}")

        return encoder, stats

    except Exception as e:
        print(f"统计量一致性测试错误: {e}")
        import traceback
        traceback.print_exc()
        return None, None

def test_upscaler_pipeline(vae_weights_path, upscaler_weights_path):
    """测试上采样器管道"""
    print(f"\n=== 测试上采样器管道 ===")

    if not os.path.exists(vae_weights_path):
        print(f"错误: VAE权重文件不存在: {vae_weights_path}")
        return None

    if not os.path.exists(upscaler_weights_path):
        print(f"错误: 上采样器权重文件不存在: {upscaler_weights_path}")
        return None

    try:
        # 1. 加载VAE编码器和统计量
        encoder = SimpleVideoEncoder(compute_dtype=mx.float32)
        load_vae_encoder_weights(encoder, vae_weights_path)
        stats = encoder.per_channel_statistics

        # 2. 加载上采样器
        upscaler = SpatialUpscaler()
        load_spatial_upscaler_weights(upscaler, upscaler_weights_path)
        print(f"上采样器加载成功")

        # 3. 模拟两阶段流程
        print(f"\n模拟两阶段流程:")

        # 生成Stage-1潜在表示（模拟生成结果）
        batch_size = 1
        channels = 128
        frames = 1
        height = 36  # 576/16
        width = 64   # 1024/16

        # 创建归一化的潜在表示（符合生成器输出）
        stage1_latent_norm = mx.random.normal(loc=0, scale=1, shape=(batch_size, channels, frames, height, width))
        print_stats(stage1_latent_norm, "Stage-1潜在表示（归一化）")

        # 步骤1: 反归一化
        latent_unnorm = stats.un_normalize(stage1_latent_norm)
        np_unnorm = print_stats(latent_unnorm, "反归一化后")

        # 步骤2: 上采样
        with mx.stream(mx.cpu):
            upscaled_unnorm = upscaler(latent_unnorm)
            mx.eval(upscaled_unnorm)
        np_upscaled = print_stats(upscaled_unnorm, "上采样后（原始）")

        # 步骤3: 重新归一化
        upscaled_latent = stats.normalize(upscaled_unnorm)
        np_final = print_stats(upscaled_latent, "重新归一化后")

        # 4. 检查数值稳定性
        print(f"\n数值稳定性检查:")

        # 检查上采样后范围是否合理
        extreme_threshold = 100
        extreme_count = np.sum(np.abs(np_upscaled) > extreme_threshold)
        if extreme_count > 0:
            print(f"  ⚠️ 警告: {extreme_count}个值超过阈值±{extreme_threshold}")
            print(f"    最大绝对值: {np.abs(np_upscaled).max():.6f}")

        # 检查NaN/Inf
        if np.any(np.isnan(np_upscaled)):
            print("  ❌ 错误: 上采样结果包含NaN!")
        if np.any(np.isinf(np_upscaled)):
            print("  ❌ 错误: 上采样结果包含Inf!")

        # 检查统计量应用一致性
        print(f"\n统计量应用一致性检查:")

        # 计算每个通道的均值和方差
        for i in range(min(5, channels)):  # 只检查前5个通道
            channel_unnorm = np_unnorm[0, i, 0, :, :]
            channel_upscaled = np_upscaled[0, i, 0, :, :]

            mean_diff = abs(channel_upscaled.mean() - stats.mean_of_means[i])
            std_diff = abs(channel_upscaled.std() - stats.std_of_means[i])

            if mean_diff > 0.1 or std_diff > 0.1:
                print(f"  通道{i}: 均值差异={mean_diff:.3f}, 标准差差异={std_diff:.3f}")

        # 5. 测试解码器兼容性（可选）
        print(f"\n测试解码器兼容性:")
        try:
            decoder = SimpleVideoDecoder(compute_dtype=mx.float32)
            load_vae_decoder_weights(decoder, vae_weights_path)
            print(f"  解码器加载成功")

            # 测试解码Stage-1潜在表示
            with mx.stream(mx.cpu):
                decoded_stage1 = decoder(stage1_latent_norm)
                mx.eval(decoded_stage1)

            np_decoded1 = print_stats(decoded_stage1, "Stage-1解码结果")

            # 测试解码上采样后潜在表示
            with mx.stream(mx.cpu):
                decoded_final = decoder(upscaled_latent)
                mx.eval(decoded_final)

            np_decoded2 = print_stats(decoded_final, "上采样后解码结果")

            # 检查解码结果范围是否合理（应为-1到1之间）
            if np_decoded2.min() < -2 or np_decoded2.max() > 2:
                print(f"  ⚠️ 警告: 解码结果超出预期范围 [-1, 1]")
                print(f"    实际范围: [{np_decoded2.min():.3f}, {np_decoded2.max():.3f}]")

        except Exception as e:
            print(f"  解码器测试跳过: {e}")

        return encoder, upscaler, stats

    except Exception as e:
        print(f"上采样器管道测试错误: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None

def analyze_possible_fixes(encoder, upscaler, stats):
    """分析可能的修复方案"""
    print(f"\n=== 分析可能的修复方案 ===")

    if stats is None:
        print("统计量不可用，无法分析")
        return

    print("1. 问题诊断:")
    print("   - '满屏方块'表明解码器输出被量化到少数离散值")
    print("   - 通常由以下原因导致:")
    print("     a) 上采样器输出超出解码器预期范围")
    print("     b) 统计量应用错误（归一化/反归一化）")
    print("     c) 解码器激活函数饱和（如tanh输出被截断）")

    print("\n2. 潜在修复方案:")

    # 方案A: 调整统计量
    print("\n方案A: 调整统计量（临时修复）")
    print("   - 检查std_of_means是否包含极小值（接近零）")
    print("   - 如果存在，可以添加一个小epsilon防止除零")
    print("   - 代码修改:")
    print("     ```python")
    print("     def normalize(self, x):")
    print("         std = self.std_of_means.reshape(1, -1, 1, 1, 1)")
    print("         mean = self.mean_of_means.reshape(1, -1, 1, 1, 1)")
    print("         # 添加epsilon防止除零")
    print("         std = mx.maximum(std, 1e-6)")
    print("         return (x - mean) / std")
    print("     ```")

    # 方案B: 限制上采样器输出
    print("\n方案B: 限制上采样器输出范围")
    print("   - 在上采样后添加裁剪操作")
    print("   - 代码修改 (keyframe_interpolation.py 第423行后):")
    print("     ```python")
    print("     upscaled_unnorm = self.spatial_upscaler(latent_unnorm)")
    print("     # 添加裁剪")
    print("     upscaled_unnorm = mx.clip(upscaled_unnorm, -10, 10)")
    print("     mx.eval(upscaled_unnorm)")
    print("     ```")

    # 方案C: 修改解码器输入
    print("\n方案C: 调整解码器输入尺度")
    print("   - 在解码前对潜在表示进行缩放")
    print("   - 代码修改 (keyframe_interpolation.py 第492行后):")
    print("     ```python")
    print("     final_latent = video_state_2.latent")
    print("     # 尝试缩放输入")
    print("     final_latent = final_latent * 0.9")
    print("     ```")

    # 方案D: 检查权重兼容性
    print("\n方案D: 检查权重兼容性")
    print("   - 确保上采样器权重与VAE版本匹配")
    print("   - 尝试不同版本的上采样器权重")
    print("   - 或者使用简单的双线性插值代替上采样器")

    print("\n3. 推荐调试步骤:")
    print("   a) 首先实施方案A（最简单，风险最低）")
    print("   b) 如果无效，尝试方案B（上采样器输出裁剪）")
    print("   c) 同时检查std_of_means中的极小值通道")
    print("   d) 如果可能，获取官方PyTorch实现的中间结果进行对比")

def main():
    if len(sys.argv) < 3:
        print("使用方法: python diagnose_two_stage.py <vae权重路径> <上采样器权重路径>")
        print("示例: python diagnose_two_stage.py weights/ltx-2.3/ltx-2.3-22b-distilled.safetensors weights/ltx-2.3/ltx-2.3-spatial-upscaler-x2-1.1.safetensors")
        sys.exit(1)

    vae_weights_path = sys.argv[1]
    upscaler_weights_path = sys.argv[2]

    print("=" * 60)
    print("两阶段生成问题诊断工具")
    print("=" * 60)

    # 测试统计量一致性
    encoder, stats = test_statistics_consistency(vae_weights_path)
    if encoder is None:
        print("统计量测试失败")
        sys.exit(1)

    # 测试上采样器管道
    encoder, upscaler, stats = test_upscaler_pipeline(vae_weights_path, upscaler_weights_path)
    if upscaler is None:
        print("上采样器管道测试失败")
        sys.exit(1)

    # 分析修复方案
    analyze_possible_fixes(encoder, upscaler, stats)

    print("\n=== 诊断完成 ===")
    print("根据上述分析选择修复方案并测试")

if __name__ == "__main__":
    main()