"""
AdaIN 快速风格迁移推理服务
支持任意风格图的实时风格化
"""
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from pathlib import Path

# ==================== AdaIN 核心函数 ====================


def calc_mean_std(features, eps=1e-5):
    N, C = features.shape[:2]
    features_flat = features.view(N, C, -1)
    mean = features_flat.mean(dim=2, keepdim=True).view(N, C, 1, 1)
    std = features_flat.std(dim=2, keepdim=True).view(N, C, 1, 1)
    return mean, std


def adain(content_features, style_features):
    content_mean, content_std = calc_mean_std(content_features)
    style_mean, style_std = calc_mean_std(style_features)
    normalized = style_std * (content_features - content_mean) / (content_std + 1e-5) + style_mean
    return normalized


# ==================== Decoder 网络 ====================


def decoder_net():
    return nn.Sequential(
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 256, (3, 3)),
        nn.ReLU(),
        nn.Upsample(scale_factor=2, mode='nearest'),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 256, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 256, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 256, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 128, (3, 3)),
        nn.ReLU(),
        nn.Upsample(scale_factor=2, mode='nearest'),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(128, 128, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(128, 64, (3, 3)),
        nn.ReLU(),
        nn.Upsample(scale_factor=2, mode='nearest'),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(64, 64, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(64, 3, (3, 3)),
    )


# ==================== VGG 编码器 ====================


def encoder_net():
    return nn.Sequential(
        nn.Conv2d(3, 3, (1, 1)),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(3, 64, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(64, 64, (3, 3)),
        nn.ReLU(),
        nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(64, 128, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(128, 128, (3, 3)),
        nn.ReLU(),
        nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(128, 256, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 256, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 256, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 256, (3, 3)),
        nn.ReLU(),
        nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 512, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
        nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
    )


# ==================== AdaIN 推理服务 ====================


class AdaINService:
    """AdaIN 风格迁移推理服务，单例模式"""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def initialize(self, device='cuda'):
        if self._initialized:
            return
        self.device = device

        # 模型路径
        base_dir = Path(__file__).parent
        vgg_path = base_dir / "ada_models" / "vgg_normalised.pth"
        decoder_path = base_dir / "ada_models" / "decoder.pth"

        self.encoder = encoder_net().to(device)
        self.decoder = decoder_net().to(device)

        if vgg_path.exists():
            self.encoder.load_state_dict(torch.load(vgg_path, map_location=device, weights_only=True))
        else:
            raise FileNotFoundError(f"AdaIN encoder model not found: {vgg_path}")

        if decoder_path.exists():
            self.decoder.load_state_dict(torch.load(decoder_path, map_location=device, weights_only=True))
        else:
            raise FileNotFoundError(f"AdaIN decoder model not found: {decoder_path}")

        self.encoder.eval()
        self.decoder.eval()
        self._initialized = True
        print(f"AdaIN service initialized on {device}")

    def load_style_image(self, image_path_or_array, target_size=None):
        """加载风格图并编码"""
        if isinstance(image_path_or_array, str):
            img = Image.open(image_path_or_array).convert('RGB')
        elif isinstance(image_path_or_array, np.ndarray):
            img = Image.fromarray(image_path_or_array)
        else:
            img = image_path_or_array

        if target_size is not None:
            w, h = img.size
            if w < h:
                new_w, new_h = target_size, int(h * target_size / w)
            else:
                new_h, new_w = target_size, int(w * target_size / h)
            img = img.resize((new_w, new_h), Image.LANCZOS)

        img_tensor = torch.from_numpy(np.array(img).astype(np.float32) / 255.0)
        img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)
        return img_tensor

    def extract_style_features(self, style_tensor):
        """提取风格特征（只提取一次，后续复用）"""
        with torch.no_grad():
            return self.encoder[:31](style_tensor)

    def process_frame_numpy(self, content_frame_numpy, style_features, alpha=1.0):
        """
        对视频帧做 AdaIN 风格化
        content_frame_numpy: numpy array (H, W, 3) uint8
        style_features: 预提取的风格特征 tensor
        alpha: 风格强度 (0~1)
        返回: numpy array (H, W, 3) uint8
        """
        # numpy -> tensor
        img_tensor = torch.from_numpy(content_frame_numpy.astype(np.float32) / 255.0)
        img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)

        # 确保尺寸与风格特征匹配（编码器输出尺寸）
        # 计算 encoder 期望的输入尺寸：风格特征尺寸 * 2^(下采样次数=4) = 风格特征尺寸 * 16
        _, _, sf_h, sf_w = style_features.shape
        expected_h = sf_h * 16
        expected_w = sf_w * 16
        if img_tensor.shape[2] != expected_h or img_tensor.shape[3] != expected_w:
            img_tensor = F.interpolate(img_tensor, size=(expected_h, expected_w),
                                       mode='bilinear', align_corners=True)

        with torch.no_grad():
            content_features = self.encoder[:31](img_tensor)
            t = adain(content_features, style_features)
            if alpha < 1.0:
                t = alpha * t + (1 - alpha) * content_features
            output = self.decoder(t)
            output = output.clamp(0, 1)

        # tensor -> numpy
        output = output[0].permute(1, 2, 0).cpu().numpy()
        output = (output * 255).astype(np.uint8)
        return output


# ==================== 全局实例 ====================
adain_service = AdaINService()