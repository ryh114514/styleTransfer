"""
MobileStyleNet 推理服务
支持加载任意已训练的 MobileStyleNet 模型进行实时推理
"""
import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mobile_net import MobileNet
from utils import VGG_MEAN, VGG_STD, get_inversed_image, get_val_transform

import albumentations as A
import cv2


class MobileStyleService:
    """MobileStyleNet 推理引擎"""

    def __init__(self):
        self._models: dict[str, dict] = {}  # model_id -> {model, device}
        self._default_device = 'cuda' if torch.cuda.is_available() else 'cpu'

    def load_model(self, model_id: str, model_path: str, device=None):
        """加载模型权重"""
        if device is None:
            device = self._default_device

        if model_id in self._models:
            # 已加载，检查是否需要切换设备
            if self._models[model_id]["device"] == device:
                return self._models[model_id]["model"]
            # 设备不同，重新加载
            model = self._models[model_id]["model"]
            model.to(device)
            self._models[model_id]["device"] = device
            return model

        model = MobileNet().to(device)
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
        model.eval()

        self._models[model_id] = {"model": model, "device": device}
        print(f"Loaded MobileStyleNet model: {model_id} on {device}")
        return model

    def unload_model(self, model_id: str):
        """卸载模型释放显存"""
        if model_id in self._models:
            del self._models[model_id]
            torch.cuda.empty_cache()

    def process_frame_numpy(self, model_id: str, model_path: str,
                            content_frame_numpy: np.ndarray) -> np.ndarray:
        """
        对视频帧做 MobileStyleNet 风格化
        content_frame_numpy: numpy array (H, W, 3) uint8 BGR (from cv2)
        返回: numpy array (H, W, 3) uint8 BGR
        """
        model = self.load_model(model_id, model_path)
        device = self._models[model_id]["device"]

        # BGR -> RGB
        img_rgb = cv2.cvtColor(content_frame_numpy, cv2.COLOR_BGR2RGB)

        # 应用与训练一致的归一化 (albumentations)
        aug = get_val_transform()
        transformed = aug(image=img_rgb)
        img_tensor = transformed['image'].unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(img_tensor)
            output = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
            output = np.clip(get_inversed_image(output), 0, 1)

        # RGB -> BGR, 0~1 -> uint8
        output = (output[:, :, ::-1] * 255).astype(np.uint8)
        return output

    def process_frame_tensor(self, model, img_tensor: torch.Tensor) -> torch.Tensor:
        """
        直接处理归一化后的 tensor (与训练时预处理一致)
        img_tensor: (1, 3, H, W) normalized
        """
        with torch.no_grad():
            output = model(img_tensor)
            # 逆归一化到 [0,1] 范围
            output = output * torch.tensor(VGG_STD, device=output.device).view(1, 3, 1, 1) + \
                     torch.tensor(VGG_MEAN, device=output.device).view(1, 3, 1, 1)
            output = output.clamp(0, 1)
        return output


# ==================== 全局实例 ====================
mobilestyle_service = MobileStyleService()