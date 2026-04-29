#!/usr/bin/env python3
"""检查权重文件中的VAE encoder权重"""

import sys
from safetensors import safe_open
import json

def check_vae_weights(weights_path):
    """检查权重文件中的VAE相关权重"""
    print(f"检查权重文件: {weights_path}")

    try:
        with safe_open(weights_path, framework="pt") as f:
            # 获取所有键
            all_keys = list(f.keys())
            print(f"总键数: {len(all_keys)}")

            # 分类统计
            vae_keys = [k for k in all_keys if 'vae' in k.lower()]
            audio_vae_keys = [k for k in all_keys if 'audio_vae' in k]
            video_vae_keys = [k for k in all_keys if 'vae.' in k and 'audio_vae' not in k]

            print(f"\n所有VAE相关键: {len(vae_keys)}")
            print(f"Audio VAE键: {len(audio_vae_keys)}")
            print(f"Video VAE键: {len(video_vae_keys)}")

            # 检查视频VAE encoder
            video_encoder_keys = [k for k in video_vae_keys if 'encoder' in k]
            video_decoder_keys = [k for k in video_vae_keys if 'decoder' in k]

            print(f"\n视频VAE encoder键: {len(video_encoder_keys)}")
            if video_encoder_keys:
                print("前10个encoder键:")
                for k in video_encoder_keys[:10]:
                    print(f"  {k}")

            print(f"\n视频VAE decoder键: {len(video_decoder_keys)}")
            if video_decoder_keys:
                print("前10个decoder键:")
                for k in video_decoder_keys[:10]:
                    print(f"  {k}")

            # 检查元数据
            metadata = f.metadata() or {}
            print(f"\n元数据键: {list(metadata.keys())}")

            if 'config' in metadata:
                try:
                    config = json.loads(metadata['config'])
                    print(f"\n配置信息:")
                    if 'vae' in config:
                        vae_config = config['vae']
                        print(f"  VAE配置: {list(vae_config.keys())}")
                        if 'encoder_blocks' in vae_config:
                            print(f"  Encoder块数: {len(vae_config['encoder_blocks'])}")
                        if 'decoder_blocks' in vae_config:
                            print(f"  Decoder块数: {len(vae_config['decoder_blocks'])}")
                except:
                    print("  无法解析配置JSON")

            # 统计关键前缀
            prefixes = set()
            for key in all_keys:
                if '.' in key:
                    prefix = key.split('.')[0]
                    prefixes.add(prefix)

            print(f"\n所有前缀: {sorted(prefixes)}")

            # 检查transformer权重
            transformer_keys = [k for k in all_keys if 'transformer' in k or 'velocity_model' in k]
            print(f"\nTransformer键: {len(transformer_keys)}")

    except Exception as e:
        print(f"错误: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("使用方法: python check_vae_weights.py <权重文件路径>")
        sys.exit(1)

    check_vae_weights(sys.argv[1])