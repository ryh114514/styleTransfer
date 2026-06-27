#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
AdaIN 快速风格迁移
基于论文: "Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization"
原始项目: https://github.com/naoto0804/pytorch-AdaIN

使用预训练模型:
  - AdaIN/vgg_normalised.pth  (编码器)
  - AdaIN/decoder.pth         (解码器)

用法:
  python AdaIN/adain_style_transfer.py
  (交互式输入，按提示输入内容图、风格图路径等参数)
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import numpy as np

# ==================== AdaIN 核心函数 ====================

def calc_mean_std(features, eps=1e-5):
    """计算特征图的均值和标准差 (对 HW 维度)"""
    N, C = features.shape[:2]
    features_flat = features.view(N, C, -1)
    mean = features_flat.mean(dim=2, keepdim=True).view(N, C, 1, 1)
    std = features_flat.std(dim=2, keepdim=True).view(N, C, 1, 1)
    return mean, std


def adain(content_features, style_features):
    """
    Adaptive Instance Normalization
    将 content_features 的均值和标准差对齐到 style_features 的均值和标准差
    """
    content_mean, content_std = calc_mean_std(content_features)
    style_mean, style_std = calc_mean_std(style_features)
    normalized = style_std * (content_features - content_mean) / (content_std + 1e-5) + style_mean
    return normalized


# ==================== 网络定义 ====================
# 与原始 pytorch-AdaIN 项目 (https://github.com/naoto0804/pytorch-AdaIN) 完全一致

def decoder_net():
    """构建 Decoder 网络，与 decoder.pth 权重匹配"""
    return nn.Sequential(
        nn.ReflectionPad2d((1, 1, 1, 1)),          # 0
        nn.Conv2d(512, 256, (3, 3)),               # 1
        nn.ReLU(),                                  # 2
        nn.Upsample(scale_factor=2, mode='nearest'),# 3
        nn.ReflectionPad2d((1, 1, 1, 1)),          # 4
        nn.Conv2d(256, 256, (3, 3)),               # 5
        nn.ReLU(),                                  # 6
        nn.ReflectionPad2d((1, 1, 1, 1)),          # 7
        nn.Conv2d(256, 256, (3, 3)),               # 8
        nn.ReLU(),                                  # 9
        nn.ReflectionPad2d((1, 1, 1, 1)),          # 10
        nn.Conv2d(256, 256, (3, 3)),               # 11
        nn.ReLU(),                                  # 12
        nn.ReflectionPad2d((1, 1, 1, 1)),          # 13
        nn.Conv2d(256, 128, (3, 3)),               # 14
        nn.ReLU(),                                  # 15
        nn.Upsample(scale_factor=2, mode='nearest'),# 16
        nn.ReflectionPad2d((1, 1, 1, 1)),          # 17
        nn.Conv2d(128, 128, (3, 3)),               # 18
        nn.ReLU(),                                  # 19
        nn.ReflectionPad2d((1, 1, 1, 1)),          # 20
        nn.Conv2d(128, 64, (3, 3)),                # 21
        nn.ReLU(),                                  # 22
        nn.Upsample(scale_factor=2, mode='nearest'),# 23
        nn.ReflectionPad2d((1, 1, 1, 1)),          # 24
        nn.Conv2d(64, 64, (3, 3)),                 # 25
        nn.ReLU(),                                  # 26
        nn.ReflectionPad2d((1, 1, 1, 1)),          # 27
        nn.Conv2d(64, 3, (3, 3)),                  # 28
    )


def encoder_net():
    """构建 VGG 编码器网络，与 vgg_normalised.pth 权重匹配"""
    return nn.Sequential(
        nn.Conv2d(3, 3, (1, 1)),                    # 0
        nn.ReflectionPad2d((1, 1, 1, 1)),          # 1
        nn.Conv2d(3, 64, (3, 3)),                  # 2: conv1_1
        nn.ReLU(),                                  # 3: relu1-1
        nn.ReflectionPad2d((1, 1, 1, 1)),          # 4
        nn.Conv2d(64, 64, (3, 3)),                 # 5: conv1_2
        nn.ReLU(),                                  # 6: relu1-2
        nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),  # 7: pool1
        nn.ReflectionPad2d((1, 1, 1, 1)),          # 8
        nn.Conv2d(64, 128, (3, 3)),                # 9: conv2_1
        nn.ReLU(),                                  # 10: relu2-1
        nn.ReflectionPad2d((1, 1, 1, 1)),          # 11
        nn.Conv2d(128, 128, (3, 3)),               # 12: conv2_2
        nn.ReLU(),                                  # 13: relu2-2
        nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),  # 14: pool2
        nn.ReflectionPad2d((1, 1, 1, 1)),          # 15
        nn.Conv2d(128, 256, (3, 3)),               # 16: conv3_1
        nn.ReLU(),                                  # 17: relu3-1
        nn.ReflectionPad2d((1, 1, 1, 1)),          # 18
        nn.Conv2d(256, 256, (3, 3)),               # 19: conv3_2
        nn.ReLU(),                                  # 20: relu3-2
        nn.ReflectionPad2d((1, 1, 1, 1)),          # 21
        nn.Conv2d(256, 256, (3, 3)),               # 22: conv3_3
        nn.ReLU(),                                  # 23: relu3-3
        nn.ReflectionPad2d((1, 1, 1, 1)),          # 24
        nn.Conv2d(256, 256, (3, 3)),               # 25: conv3_4
        nn.ReLU(),                                  # 26: relu3-4
        nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),  # 27: pool3
        nn.ReflectionPad2d((1, 1, 1, 1)),          # 28
        nn.Conv2d(256, 512, (3, 3)),               # 29: conv4_1
        nn.ReLU(),                                  # 30: relu4-1 (last layer used)
        nn.ReflectionPad2d((1, 1, 1, 1)),          # 31
        nn.Conv2d(512, 512, (3, 3)),               # 32: conv4_2
        nn.ReLU(),                                  # 33: relu4-2
        nn.ReflectionPad2d((1, 1, 1, 1)),          # 34
        nn.Conv2d(512, 512, (3, 3)),               # 35: conv4_3
        nn.ReLU(),                                  # 36: relu4-3
        nn.ReflectionPad2d((1, 1, 1, 1)),          # 37
        nn.Conv2d(512, 512, (3, 3)),               # 38: conv4_4
        nn.ReLU(),                                  # 39: relu4-4
        nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),  # 40: pool4
        nn.ReflectionPad2d((1, 1, 1, 1)),          # 41
        nn.Conv2d(512, 512, (3, 3)),               # 42: conv5_1
        nn.ReLU(),                                  # 43: relu5-1
        nn.ReflectionPad2d((1, 1, 1, 1)),          # 44
        nn.Conv2d(512, 512, (3, 3)),               # 45: conv5_2
        nn.ReLU(),                                  # 46: relu5-2
        nn.ReflectionPad2d((1, 1, 1, 1)),          # 47
        nn.Conv2d(512, 512, (3, 3)),               # 48: conv5_3
        nn.ReLU(),                                  # 49: relu5-3
        nn.ReflectionPad2d((1, 1, 1, 1)),          # 50
        nn.Conv2d(512, 512, (3, 3)),               # 51: conv5_4
        nn.ReLU(),                                  # 52: relu5-4
    )


# ==================== 图像处理 ====================

def load_image(image_path, target_size=None, device='cpu'):
    """加载并预处理图像"""
    img = Image.open(image_path).convert('RGB')
    
    if target_size is not None:
        # 保持宽高比，短边缩放到 target_size
        w, h = img.size
        if w < h:
            new_w = target_size
            new_h = int(h * target_size / w)
        else:
            new_h = target_size
            new_w = int(w * target_size / h)
        img = img.resize((new_w, new_h), Image.LANCZOS)
    
    # 转换为 tensor: (1, 3, H, W)，值范围 [0, 1]
    img_tensor = torch.from_numpy(np.array(img).astype(np.float32) / 255.0)
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0).to(device)
    return img_tensor


def save_image(path, tensor):
    """保存图像 tensor 到文件"""
    if tensor.dim() == 4:
        tensor = tensor[0]
    
    tensor = tensor.clamp(0, 1).cpu().detach()
    
    img_array = tensor.numpy()
    img_array = np.transpose(img_array, (1, 2, 0))
    img_array = (img_array * 255).astype(np.uint8)
    
    Image.fromarray(img_array).save(path)


def make_same_size(content_img, style_img):
    """将内容图和风格图缩放到相同尺寸"""
    _, _, h1, w1 = content_img.shape
    _, _, h2, w2 = style_img.shape
    
    h = min(h1, h2)
    w = min(w1, w2)
    
    if h1 != h or w1 != w:
        content_img = F.interpolate(content_img, size=(h, w), mode='bilinear', align_corners=True)
    if h2 != h or w2 != w:
        style_img = F.interpolate(style_img, size=(h, w), mode='bilinear', align_corners=True)
    
    return content_img, style_img


# ==================== 主函数 ====================

def style_transfer(content_path, style_path, output_path, alpha=1.0, size=None, device='cpu'):
    """
    执行 AdaIN 风格迁移
    
    参数:
        content_path: 内容图片路径
        style_path: 风格图片路径
        output_path: 输出图片路径
        alpha: 风格强度 (0~1)，1 为完全风格化，0 为保留原内容
        size: 输出图像短边尺寸 (None 表示保持原尺寸)
        device: 运行设备
    """
    print("=" * 60)
    print("AdaIN 快速风格迁移")
    print("=" * 60)
    print(f"设备: {device}")
    print(f"风格强度 alpha: {alpha}")
    print()
    
    # 1. 加载模型
    print("1. 加载预训练模型...")
    encoder = encoder_net().to(device)
    decoder = decoder_net().to(device)
    
    # 加载权重
    encoder.load_state_dict(torch.load('AdaIN/vgg_normalised.pth', map_location=device, weights_only=True))
    decoder.load_state_dict(torch.load('AdaIN/decoder.pth', map_location=device, weights_only=True))
    
    encoder.eval()
    decoder.eval()
    print("   ✓ 编码器和解码器加载完成")
    
    # 2. 加载图像
    print("2. 加载图像...")
    content_img = load_image(content_path, target_size=size, device=device)
    style_img = load_image(style_path, target_size=size, device=device)
    
    # 确保尺寸一致
    content_img, style_img = make_same_size(content_img, style_img)
    print(f"   ✓ 内容图: {content_img.shape[3]}x{content_img.shape[2]}")
    print(f"   ✓ 风格图: {style_img.shape[3]}x{style_img.shape[2]}")
    
    # 3. 执行风格迁移
    print("3. 执行 AdaIN 风格迁移...")
    with torch.no_grad():
        # 编码: 只用到 relu4_1 (索引 0~30)
        content_features = encoder[:31](content_img)
        style_features = encoder[:31](style_img)
        
        # AdaIN
        t = adain(content_features, style_features)
        
        # 风格强度控制
        if alpha < 1.0:
            t = alpha * t + (1 - alpha) * content_features
        
        # 解码
        output = decoder(t)
    
    print("   ✓ 风格迁移完成")
    
    # 4. 保存结果
    print(f"4. 保存结果到: {output_path}")
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    save_image(output_path, output)
    
    print("=" * 60)
    print("完成!")
    print("=" * 60)
    
    return output


def main():
    print("=" * 60)
    print("  AdaIN 快速风格迁移 - 交互模式")
    print("=" * 60)
    print()
    
    # 检查模型文件
    if not os.path.exists('Adain/vgg_normalised.pth'):
        print("❌ 编码器模型不存在: Adain/vgg_normalised.pth")
        sys.exit(1)
    if not os.path.exists('Adain/decoder.pth'):
        print("❌ 解码器模型不存在: Adain/decoder.pth")
        sys.exit(1)
    
    # 1. 内容图片路径
    default_content = 'images/cat.jpg'
    content_path = input(f"请输入内容图片路径 [默认: {default_content}]: ").strip()
    if not content_path:
        content_path = default_content
    while not os.path.exists(content_path):
        print(f"❌ 内容图片不存在: {content_path}")
        content_path = input(f"请重新输入内容图片路径 [默认: {default_content}]: ").strip()
        if not content_path:
            content_path = default_content
            if os.path.exists(content_path):
                break
    
    # 2. 风格图片路径
    default_style = 'images/monet.jpg'
    style_path = input(f"请输入风格图片路径 [默认: {default_style}]: ").strip()
    if not style_path:
        style_path = default_style
    while not os.path.exists(style_path):
        print(f"❌ 风格图片不存在: {style_path}")
        style_path = input(f"请重新输入风格图片路径 [默认: {default_style}]: ").strip()
        if not style_path:
            style_path = default_style
            if os.path.exists(style_path):
                break
    
    # 3. 输出图片路径
    default_output = 'AdaIN/result.png'
    output_path = input(f"请输入输出图片路径 [默认: {default_output}]: ").strip()
    if not output_path:
        output_path = default_output
    
    # 4. 风格强度 alpha
    alpha_str = input(f"请输入风格强度 alpha 0~1 [默认: 1.0]: ").strip()
    if not alpha_str:
        alpha = 1.0
    else:
        try:
            alpha = float(alpha_str)
            alpha = max(0.0, min(1.0, alpha))
        except ValueError:
            print("⚠ 输入无效，使用默认值 alpha=1.0")
            alpha = 1.0
    
    # 5. 输出图像短边尺寸
    size_str = input(f"请输入输出图像短边尺寸 (回车保持原尺寸): ").strip()
    if not size_str:
        size = None
    else:
        try:
            size = int(size_str)
            if size <= 0:
                print("⚠ 尺寸必须为正整数，使用原尺寸")
                size = None
        except ValueError:
            print("⚠ 输入无效，使用原尺寸")
            size = None
    
    # 6. 设备选择
    cpu_choice = input(f"是否强制使用 CPU? (y/n, 回车自动选择) [默认: n]: ").strip().lower()
    if cpu_choice == 'y' or cpu_choice == 'yes':
        device = 'cpu'
    else:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print()
    
    # 执行风格迁移
    style_transfer(
        content_path=content_path,
        style_path=style_path,
        output_path=output_path,
        alpha=alpha,
        size=size,
        device=device
    )


if __name__ == '__main__':
    main()
