#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MobileStyleNet 交互式推理脚本
功能：
  1. 交互式输入内容图片路径
  2. 加载训练好的模型进行风格迁移
  3. 显示并保存风格化结果

用法：
  python test.py
  (交互式输入参数)
"""

import os
import sys
import torch
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mobile_net import MobileNet
from utils import get_inversed_image

# ==================== 噪声参数 ====================
NOISE_RATIO = 0.7  # 噪声强度，与 neural_style_transfer_pytorch.py 保持一致

# ==================== 图像处理 ====================

def load_image(image_path, device='cpu'):
    """加载并预处理图像（与训练时一致）"""
    from utils import get_val_transform
    import cv2
    import numpy as np
    
    # 修改开始：使用 np.fromfile 和 cv2.imdecode 支持中文路径
    img_array = np.fromfile(image_path, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    # 修改结束
    
    if img is None:
        raise RuntimeError(f"无法加载图片: {image_path}")
    
    # BGR 转 RGB
    img = img[:, :, ::-1]
    
    aug = get_val_transform()
    inp_img = aug(image=img)['image']
    return inp_img.to(device)



def generate_noise_image(content_image, noise_ratio=NOISE_RATIO):
    """
    生成带噪声的图像作为模型输入
    与 neural_style_transfer_pytorch.py 中的实现一致
    """
    noise_image = torch.rand_like(content_image) - 0.5  # 随机噪声，范围在[-0.5, 0.5]
    input_image = noise_image * noise_ratio + content_image
    return input_image


def tensor_to_display(tensor):
    """
    将归一化的 tensor 转换为可显示的 numpy 图像 (0~1)
    tensor: (C, H, W) 或 (H, W, C)
    """
    if tensor.dim() == 3 and tensor.shape[0] in (1, 3):
        # (C, H, W) -> (H, W, C)
        img = tensor.detach().cpu().permute(1, 2, 0).numpy()
    else:
        img = tensor.detach().cpu().numpy()
    img = np.clip(get_inversed_image(img), 0, 1)
    return img


def process_image(model, img_tensor):
    """用模型处理单张图片"""
    model.eval()
    with torch.no_grad():
        out_image = model(img_tensor.unsqueeze(0))
        out_image = out_image.squeeze(0).permute(1, 2, 0)
        out_image = out_image.detach().cpu().numpy()
        out_image = np.clip(get_inversed_image(out_image), 0, 1)
        return out_image


def save_result(image_array, output_path):
    """保存结果图像"""
    img_uint8 = np.uint8(image_array * 255)[:, :, ::-1]  # RGB -> BGR for cv2
    import cv2
    cv2.imwrite(output_path, img_uint8)
    print(f"  结果已保存到: {output_path}")


def show_images(content_img, style_img, noisy_img, result_img):
    """显示内容图、风格图（如果有）、噪声图和结果图"""
    if style_img is not None:
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        
        axes[0].imshow(content_img)
        axes[0].set_title('Content Image', fontsize=12)
        axes[0].axis('off')
        
        axes[1].imshow(style_img)
        axes[1].set_title('Style Image', fontsize=12)
        axes[1].axis('off')
        
        axes[2].imshow(noisy_img)
        axes[2].set_title('Noisy Input', fontsize=12)
        axes[2].axis('off')
        
        axes[3].imshow(result_img)
        axes[3].set_title('Stylized Result', fontsize=12)
        axes[3].axis('off')
    else:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(content_img)
        axes[0].set_title('Content Image', fontsize=12)
        axes[0].axis('off')
        
        axes[1].imshow(noisy_img)
        axes[1].set_title('Noisy Input', fontsize=12)
        axes[1].axis('off')
        
        axes[2].imshow(result_img)
        axes[2].set_title('Stylized Result', fontsize=12)
        axes[2].axis('off')
    
    plt.tight_layout()
    plt.show()


# ==================== 交互式主函数 ====================

def main():
    print("=" * 60)
    print("  MobileStyleNet 交互式推理")
    print("  加载训练好的模型进行风格迁移")
    print("=" * 60)
    print()
    
    # 1. 模型权重路径
    default_weights = os.path.join(os.path.dirname(os.path.abspath(__file__)), 
                                   'my_style.pth')
    weights_path = input(f"请输入模型权重路径 [默认: {default_weights}]: ").strip()
    if not weights_path:
        weights_path = default_weights
    while not os.path.isfile(weights_path):
        print(f"❌ 模型文件不存在: {weights_path}")
        weights_path = input(f"请重新输入模型权重路径: ").strip()
        if not weights_path:
            weights_path = default_weights
            if os.path.isfile(weights_path):
                break
    
    # 2. 内容图片路径
    default_content = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                   'images', '微信图片_20260428152001_394_89.jpg')
    content_path = input(f"请输入内容图片路径 [默认: {default_content}]: ").strip()
    if not content_path:
        content_path = default_content
    while not os.path.isfile(content_path):
        print(f"❌ 文件不存在: {content_path}")
        content_path = input(f"请重新输入内容图片路径: ").strip()
        if not content_path:
            content_path = default_content
            if os.path.isfile(content_path):
                break
    
    # 3. 风格图片路径（可选，仅用于显示对比）
    default_style = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                 'images', 'monet.jpg')
    style_path = input(f"请输入风格图片路径 (可选，仅用于显示对比，直接回车跳过) [默认: 跳过]: ").strip()
    if style_path and not os.path.isfile(style_path):
        print(f"⚠ 风格图片不存在: {style_path}，跳过")
        style_path = None
    elif not style_path:
        style_path = None
    
    # 4. 输出路径
    default_output = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'result.png')
    output_path = input(f"请输入输出图片路径 [默认: {default_output}]: ").strip()
    if not output_path:
        output_path = default_output
    
    # 5. 设备选择
    cpu_choice = input(f"是否强制使用 CPU? (y/n, 回车自动选择) [默认: n]: ").strip().lower()
    if cpu_choice in ('y', 'yes'):
        device = 'cpu'
    else:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print()
    print("=" * 60)
    print("推理配置:")
    print(f"  模型权重: {weights_path}")
    print(f"  内容图片: {content_path}")
    if style_path:
        print(f"  风格图片: {style_path} (仅显示对比)")
    print(f"  输出路径: {output_path}")
    print(f"  设备: {device}")
    print("=" * 60)
    print()
    
    # 加载模型
    print("1. 加载模型...")
    model = MobileNet().to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    print(f"   ✓ 模型加载完成")
    
    # 加载内容图
    print("2. 加载内容图片...")
    content_tensor = load_image(content_path, device)
    print(f"   ✓ 内容图加载完成: {content_tensor.shape[2]}×{content_tensor.shape[1]}")
    
    # 加载风格图（可选）
    style_img = None
    if style_path:
        style_img = Image.open(style_path).convert('RGB')
        print(f"   ✓ 风格图加载完成")
    
    # 生成带噪声的输入图像
    print("3. 生成带噪声的输入图像...")
    noisy_tensor = generate_noise_image(content_tensor)
    noisy_display = tensor_to_display(noisy_tensor)
    print(f"   ✓ 噪声图生成完成 (噪声强度: {NOISE_RATIO})")
    
    # 执行风格迁移（使用带噪声的图像作为输入）
    print("4. 执行风格迁移...")
    result_img = process_image(model, noisy_tensor)
    print(f"   ✓ 风格迁移完成")
    
    # 保存结果
    print("5. 保存结果...")
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    save_result(result_img, output_path)
    
    # 显示结果
    print("6. 显示结果...")
    content_display = Image.open(content_path).convert('RGB')
    content_display = content_display.resize((result_img.shape[1], result_img.shape[0]))
    show_images(np.array(content_display) / 255.0, 
                np.array(style_img) / 255.0 if style_img is not None else None, 
                noisy_display,
                result_img)
    
    print()
    print("=" * 60)
    print("完成!")
    print("=" * 60)


if __name__ == '__main__':
    main()
