"""
CPU/Mac-safe API text encoding for LTX-2-MLX.
Fixes: CUDA pickle deserialization error on Apple Silicon / CPU-only machines.
"""

import io
import logging
import contextlib
import sys
from typing import Tuple

import mlx.core as mx
import numpy as np
import requests
import torch
import pickle

logger = logging.getLogger(__name__)

LTXV_API_BASE_URL = "https://api.ltx.video"
API_TIMEOUT = 120

class CPU_Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # 关键修复：将 cuda 存储加载字节流强制映射到 CPU
        if module == 'torch.storage' and name == '_load_from_bytes':
            return lambda b: torch.load(io.BytesIO(b), map_location='cpu')
        else: 
            return super().find_class(module, name)

class ForceCPUUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # 将所有 torch.cuda 模块请求重定向到 torch
        if module.startswith("torch.cuda"):
            module = "torch"
        return super().find_class(module, name)

@contextlib.contextmanager
def _force_cpu_deserialize():
    """
    在 CPU 环境下安全反序列化包含 CUDA 引用的 pickle 数据。
    核心思路：
    1. 将 torch.cuda 替换为一个功能完整的虚拟模块
    2. 虚拟模块中的 is_available() 返回 True
    3. device_count() 返回 1（至少一个设备）
    4. 所有 Storage 类型从 torch 中复制，确保 pickle 可以找到类定义
    """
    # ---- 创建虚拟 CUDA 模块 ----
    class FakeCudaModule:
        def __init__(self):
            # 复制 torch 中所有包含 "Storage" 或 "Tensor" 的类
            # 这些是 pickle 反序列化时需要找到的类（例如 FloatStorage）
            for attr_name in dir(torch):
                if "Storage" in attr_name or "Tensor" in attr_name:
                    setattr(self, attr_name, getattr(torch, attr_name))

        def is_available(self):
            return True

        def device_count(self):
            return 1

        def current_device(self):
            return 0

        def set_device(self, device):
            pass

        def get_device_name(self, device=None):
            return "Fake CUDA Device"

        def get_device_capability(self, device=None):
            return (7, 5)  # 任意一个合理的 SM 版本

        def __getattr__(self, name):
            # 如果原始 torch.cuda 存在且拥有该属性，优先返回原始实现
            original_cuda = sys.modules.get("torch.cuda")
            if original_cuda is not None and hasattr(original_cuda, name):
                return getattr(original_cuda, name)
            # 否则尝试从 torch 根模块获取（如 torch.cuda.FloatTensor 回退到 torch.FloatTensor）
            if hasattr(torch, name):
                return getattr(torch, name)
            raise AttributeError(f"FakeCudaModule has no attribute '{name}'")

    fake_cuda = FakeCudaModule()

    # ---- 保存原始 torch.cuda 状态 ----
    original_cuda = sys.modules.get("torch.cuda")
    sys.modules["torch.cuda"] = fake_cuda

    # 保存并替换 torch.cuda 模块的几个关键方法（双重保险）
    # 注意：由于 sys.modules["torch.cuda"] 已替换为 fake_cuda，
    # 以下 patch 实际是在修改 fake_cuda 实例的属性
    original_is_available = torch.cuda.is_available
    original_device_count = torch.cuda.device_count
    original_current_device = torch.cuda.current_device

    torch.cuda.is_available = lambda: True
    torch.cuda.device_count = lambda: 1
    torch.cuda.current_device = lambda: 0

    try:
        yield
    finally:
        # ---- 恢复原始状态 ----
        if original_cuda is not None:
            sys.modules["torch.cuda"] = original_cuda
        else:
            sys.modules.pop("torch.cuda", None)

        # 恢复方法（注意此时 torch.cuda 可能已恢复为原始模块）
        torch.cuda.is_available = original_is_available
        torch.cuda.device_count = original_device_count
        torch.cuda.current_device = original_current_device


def encode_prompt_with_api(
    prompt: str,
    api_key: str,
    model_id: str = "ltx-video-2-19b-distilled",
    api_base_url: str = LTXV_API_BASE_URL,
) -> Tuple[mx.array, mx.array]:
    if not api_key:
        raise ValueError("API key is required")
    # if not prompt.strip():
    #     raise ValueError("Prompt cannot be empty")

    payload = {"prompt": prompt, "model_id": model_id}
    logger.info(f"Encoding via API: {prompt[:60]}...")

    try:
        response = requests.post(
            f"{api_base_url}/v1/prompt-embedding",
            json=payload,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            timeout=API_TIMEOUT,
        )
    
        if response.status_code == 401:
            raise RuntimeError("Invalid API key. Get one at: https://console.ltx.video/")
        if response.status_code != 200:
            raise RuntimeError(f"API error {response.status_code}: {response.text}")
    
        # 临时 patch torch.cuda 的关键函数
        original_is_available = torch.cuda.is_available
        original_device_count = torch.cuda.device_count
        torch.cuda.is_available = lambda: True
        torch.cuda.device_count = lambda: 1
    
        try:
            unpickler = CPU_Unpickler(io.BytesIO(response.content))
            conditioning = unpickler.load()
            print("DEBUG conditioning type:", type(conditioning))
            if isinstance(conditioning, dict):
                print("DEBUG dict keys:", conditioning.keys())
            else:
                print("DEBUG conditioning:", conditioning)
        finally:
            torch.cuda.is_available = original_is_available
            torch.cuda.device_count = original_device_count
    
        emb = None
        mask = None

        # 1. 解析可能的返回格式
        if isinstance(conditioning, list) and len(conditioning) > 0:
            inner = conditioning[0]
            if isinstance(inner, (list, tuple)) and len(inner) >= 2:
                emb = inner[0]                # 真正的嵌入张量
                meta = inner[1]               # 元数据字典
                if isinstance(meta, dict):
                    mask = meta.get('attention_mask')
            else:
                emb = inner
        elif isinstance(conditioning, tuple):
            # 兼容旧版可能的 tuple 格式
            if len(conditioning) >= 2:
                emb, mask = conditioning[:2]
            elif len(conditioning) == 1:
                emb = conditioning[0]
        elif isinstance(conditioning, dict):
            emb = conditioning.get("embedding") or conditioning.get("conditioning") or conditioning.get("prompt_embeds")
            mask = conditioning.get("attention_mask") or conditioning.get("mask") or conditioning.get("prompt_attention_mask")
        else:
            emb = conditioning

        if emb is None:
            raise ValueError("Could not extract embedding from API response")

        # ---------- 辅助函数：安全转换为 float32 NumPy 数组 ----------
        def to_float32_numpy(data):
            if torch.is_tensor(data):
                if data.dtype == torch.bfloat16:
                    data = data.float()        # bfloat16 → float32
                return data.cpu().numpy()
            elif isinstance(data, np.ndarray):
                return data.astype(np.float32)
            elif isinstance(data, list):
                # 如果列表内包含张量（极少数情况），取第一个元素递归
                if len(data) > 0 and torch.is_tensor(data[0]):
                    return to_float32_numpy(data[0])
                return np.array(data, dtype=np.float32)
            else:
                return np.array(data, dtype=np.float32)

        emb = to_float32_numpy(emb)
        if mask is not None:
            mask = to_float32_numpy(mask)
        else:
            # 自动生成 mask（形状为 (batch, seq_len)）
            if emb.ndim == 2:
                mask = np.ones(emb.shape, dtype=np.int32)
            elif emb.ndim == 3:
                mask = np.ones(emb.shape[:2], dtype=np.int32)
            else:
                mask = np.ones((1, emb.shape[0]), dtype=np.int32)

        # 确保 emb 至少二维
        if emb.ndim == 1:
            emb = emb.reshape(1, -1)

        # mask 确保为 int32
        if mask.dtype != np.int32:
            mask = mask.astype(np.int32)

        # 转为 MLX 数组
        embedding = mx.array(emb)
        attention_mask = mx.array(mask)

        logger.info(f"✓ API encoding complete: embedding={embedding.shape}, mask={attention_mask.shape}")
        return embedding, attention_mask

        
    except Exception as e:
        raise RuntimeError(f"API encoding failed: {e}")


def encode_with_gemma_api(prompt: str, api_key: str, model_id: str = "ltx-video-2-19b-distilled", **kwargs) -> Tuple[mx.array, mx.array]:
    """Drop-in replacement for local encode_with_gemma()"""
    return encode_prompt_with_api(
        prompt=prompt,
        api_key=api_key,
        model_id=model_id or kwargs.get("model_id", "ltx-video-2-19b-distilled")
    )