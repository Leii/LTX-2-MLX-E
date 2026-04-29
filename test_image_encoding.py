#!/usr/bin/env python3
"""测试图像编码过程，检查潜在问题"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mlx.core as mx
import numpy as np
from PIL import Image
import traceback

# 导入相关模块
try:
    from LTX_2_MLX.model.video_vae.simple_encoder import SimpleVideoEncoder, load_vae_encoder_weights
    from LTX_2_MLX.pipelines.keyframe_interpolation import load_image_as_tensor
    print("模块导入成功")
except ImportError as e:
    print(f"导入错误: {e}")
    traceback.print_exc()
    sys.exit(1)

def test_image_loading(image_path, target_height=576, target_width=1024):
    """测试图像加载和预处理"""
    print(f"\n=== 测试图像加载: {image_path} ===")

    if not os.path.exists(image_path):
        print(f"错误: 文件不存在: {image_path}")
        return None

    try:
        # 使用pipeline中的函数加载图像
        image_tensor = load_image_as_tensor(image_path, target_height, target_width, mx.float32)

        print(f"图像张量形状: {image_tensor.shape}")
        print(f"图像张量数据类型: {image_tensor.dtype}")

        # 检查数值范围
        img_np = np.array(image_tensor)
        print(f"数值范围: [{img_np.min():.3f}, {img_np.max():.3f}]")
        print(f"均值: {img_np.mean():.3f}, 标准差: {img_np.std():.3f}")

        # 检查是否有NaN或Inf
        if np.any(np.isnan(img_np)):
            print("警告: 图像包含NaN值!")
        if np.any(np.isinf(img_np)):
            print("警告: 图像包含Inf值!")

        return image_tensor

    except Exception as e:
        print(f"图像加载错误: {e}")
        traceback.print_exc()
        return None

def test_vae_encoder(weights_path, image_tensor):
    """测试VAE编码器"""
    print(f"\n=== 测试VAE编码器 ===")

    if not os.path.exists(weights_path):
        print(f"错误: 权重文件不存在: {weights_path}")
        return None

    try:
        # 创建编码器
        encoder = SimpleVideoEncoder(compute_dtype=mx.float32)
        print(f"编码器创建成功")

        # 尝试加载权重
        print(f"加载权重从: {weights_path}")
        load_vae_encoder_weights(encoder, weights_path)

        # 检查编码器参数
        params = dict(encoder.parameters())
        print(f"编码器参数数量: {len(params)}")

        # 编码图像
        print(f"编码图像...")
        with mx.stream(mx.cpu):
            encoded = encoder(image_tensor)
            mx.eval(encoded)

        print(f"编码后形状: {encoded.shape}")
        print(f"编码后数据类型: {encoded.dtype}")

        # 检查编码结果
        encoded_np = np.array(encoded)
        print(f"编码值范围: [{encoded_np.min():.3f}, {encoded_np.max():.3f}]")
        print(f"编码均值: {encoded_np.mean():.3f}, 标准差: {encoded_np.std():.3f}")

        # 检查异常值
        if np.any(np.isnan(encoded_np)):
            print("错误: 编码结果包含NaN!")
        if np.any(np.isinf(encoded_np)):
            print("错误: 编码结果包含Inf!")

        # 检查极端值
        extreme_threshold = 100
        extreme_count = np.sum(np.abs(encoded_np) > extreme_threshold)
        if extreme_count > 0:
            print(f"警告: {extreme_count}个值超过阈值±{extreme_threshold}")

        return encoded

    except Exception as e:
        print(f"VAE编码错误: {e}")
        traceback.print_exc()
        return None

def check_weight_loading(weights_path):
    """检查权重加载情况"""
    print(f"\n=== 检查权重加载 ===")

    from safetensors import safe_open

    with safe_open(weights_path, framework="pt") as f:
        all_keys = list(f.keys())

        # 视频VAE encoder键
        vae_encoder_keys = [k for k in all_keys if 'vae.encoder' in k and 'audio_vae' not in k]
        print(f"权重文件中的视频VAE encoder键数: {len(vae_encoder_keys)}")

        # 检查关键组件
        required_prefixes = [
            'vae.encoder.conv_in',
            'vae.encoder.down_blocks.0',
            'vae.encoder.down_blocks.1',
            'vae.encoder.conv_out',
        ]

        for prefix in required_prefixes:
            matching = [k for k in vae_encoder_keys if k.startswith(prefix)]
            print(f"  {prefix}: {len(matching)}个键")
            if len(matching) == 0:
                print(f"    警告: 没有找到{prefix}的键!")

def main():
    if len(sys.argv) < 3:
        print("使用方法: python test_image_encoding.py <图像路径> <权重路径>")
        print("示例: python test_image_encoding.py inputs/1.png weights/ltx-2.3/ltx-2.3-22b-distilled.safetensors")
        sys.exit(1)

    image_path = sys.argv[1]
    weights_path = sys.argv[2]

    # 检查权重加载
    check_weight_loading(weights_path)

    # 测试图像加载
    image_tensor = test_image_loading(image_path)
    if image_tensor is None:
        print("图像加载失败")
        sys.exit(1)

    # 测试VAE编码
    encoded = test_vae_encoder(weights_path, image_tensor)

    if encoded is not None:
        print("\n=== 测试完成 ===")
        print("如果编码结果包含极端值或异常，可能导致生成artifacts")
    else:
        print("\n=== 测试失败 ===")

if __name__ == "__main__":
    main()