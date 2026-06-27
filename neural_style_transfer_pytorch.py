#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
神经风格迁移脚本 - PyTorch 版本
基于吴恩达深度学习课程中的神经风格迁移实现
使用 PyTorch 重写

特点：
1. 支持 GPU 加速（如果可用）
2. 自动下载预训练 VGG19 模型
3. 提供离线使用选项
4. 兼容原始 TensorFlow 版本的配置
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import models
from torch.optim.lr_scheduler import CosineAnnealingLR
from PIL import Image
#import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置参数 ====================
# 在这里设置你的图片路径
CONTENT_IMAGE_PATH = "images/0f7fbfe0eb947322027ac7deb4ff02ed.jpg"          # 内容图片路径
STYLE_IMAGE_PATH = "images/屏幕截图 2025-10-18 171132.jpg"             # 风格图片路径
OUTPUT_DIR = "output_pytorch/"                    # 输出目录
MODEL_CACHE_DIR = "model_cache/"                  # 模型缓存目录

# 图像尺寸配置
IMAGE_WIDTH = 400
IMAGE_HEIGHT = 300
COLOR_CHANNELS = 3
NOISE_RATIO = 0.7

# 风格层配置（对应 VGG19 的层）
# PyTorch 使用数字索引：0=conv1_1, 5=conv2_1, 10=conv3_1, 19=conv4_1, 28=conv5_1
STYLE_LAYERS = [
    # 块1 (浅层): 捕捉颜色、基础边缘和细微笔触
    ('0', 0.15),   # conv1_1 - 基础颜色与最细纹理
    ('2', 0.10),   # conv1_2 - 强化基础纹理和笔触感
    
    # 块2 (中浅层): 提取简单纹理模式和局部结构
    ('5', 0.10),   # conv2_1 - 简单图案和局部风格
    ('7', 0.08),   # conv2_2 - 进一步强化块2的纹理特征
    
    # 块3 (中层): 捕捉复杂的纹理、笔触排列和风格化图案
    ('10', 0.12),  # conv3_1 - 复杂纹理和风格化图案开始显现
    ('12', 0.10),  # conv3_2 - 强化中层纹理的连贯性
    
    # 块4 (中深层): 影响较大的风格元素和色彩氛围
    ('19', 0.10),  # conv4_1 - 显著的风格笔触和色彩区域
    ('21', 0.08),  # conv4_2 - 影响整体色彩分布和构图感
    
    # 块5 (深层): 决定整体构图、抽象氛围和高级风格
    ('28', 0.09),  # conv5_1 - 整体构图和抽象风格基调
    ('30', 0.08),  # conv5_2 - 强化深层风格的稳定性和统一性
]


# 内容层配置
# PyTorch 使用数字索引：21=conv4_2
CONTENT_LAYER = '21'  # conv4_2

# 超参数
ALPHA = 1  # 内容权重
BETA = 10000000   # 风格权重
LEARNING_RATE = 0.1


# 模型下载设置
USE_LOCAL_MODEL = False  # 设置为 True 可避免下载
MODEL_URL = "https://download.pytorch.org/models/vgg19-dcbb9e9d.pth"

# ==================== 辅助函数 ====================

def load_image(image_path, target_size=None, device='cpu'):
    """加载并预处理图像"""
    img = Image.open(image_path)
    
    if target_size:
        img = img.resize(target_size)
    
    # 转换为numpy数组并归一化到[0, 1]
    img_array = np.array(img).astype(np.float32) / 255.0
    
    # 转换为PyTorch张量并添加batch维度
    img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).unsqueeze(0).to(device)
    
    # VGG网络期望的预处理：减去均值
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)
    img_tensor = (img_tensor - mean) / std
    
    return img_tensor

def save_image(path, tensor, device='cpu'):
    """保存生成的图像"""
    # 如果是4D张量（包含batch维度），去掉batch维度
    if len(tensor.shape) == 4:
        tensor = tensor[0]
    
    # 反预处理：加回均值并乘以标准差
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(device)
    tensor = tensor * std + mean
    
    # 转换为numpy数组并反归一化到[0, 255]
    tensor = tensor.clamp(0, 1).cpu().detach().numpy()
    tensor = (tensor * 255).astype(np.uint8)
    
    # 转换维度从 (C, H, W) 到 (H, W, C)
    tensor = np.transpose(tensor, (1, 2, 0))
    
    # 保存图像
    Image.fromarray(tensor).save(path)

def generate_noise_image(content_image, noise_ratio=NOISE_RATIO):
    """生成带噪声的图像作为初始生成图像"""
    # 生成随机噪声图像
    noise_image = torch.rand_like(content_image)-0.5  # 随机噪声，范围在[-0.5, 0.5]
    
    # 设置输入图像为内容图像和噪声图像的加权平均
    input_image = noise_image  + content_image 
    
    return input_image

# ==================== 损失函数 ====================

def compute_content_loss(content_features, generated_features):
    """
    计算内容损失
    
    参数:
    content_features -- 内容图像的特征张量
    generated_features -- 生成图像的特征张量
    
    返回:
    content_loss -- 内容损失值
    """
    return F.mse_loss(content_features, generated_features)

def gram_matrix(features):
    """
    计算Gram矩阵
    
    参数:
    features -- 特征张量，形状为 (batch_size, channels, height, width)
    
    返回:
    gram -- Gram矩阵，形状为 (batch_size, channels, channels)
    """
    batch_size, channels, height, width = features.size()
    features_reshaped = features.view(batch_size, channels, height * width)
    gram = torch.bmm(features_reshaped, features_reshaped.transpose(1, 2))
    return gram / (channels * height * width)

def compute_style_loss(style_features, generated_features):
    """
    计算单层的风格损失
    
    参数:
    style_features -- 风格图像的特征张量
    generated_features -- 生成图像的特征张量
    
    返回:
    style_loss -- 单层风格损失
    """
    style_gram = gram_matrix(style_features)
    generated_gram = gram_matrix(generated_features)
    return F.mse_loss(style_gram, generated_gram)

def compute_total_loss(content_loss, style_loss, alpha=ALPHA, beta=BETA):
    """
    计算总损失
    
    参数:
    content_loss -- 内容损失
    style_loss -- 风格损失
    alpha -- 内容权重
    beta -- 风格权重
    
    返回:
    total_loss -- 总损失
    """
    return alpha * content_loss + beta * style_loss

# ==================== VGG模型 ====================

class VGG19Features(nn.Module):
    """提取VGG19特定层特征的模型"""
    def __init__(self, content_layer='conv4_2', style_layers=None):
        super(VGG19Features, self).__init__()
        
        if style_layers is None:
            style_layers = ['conv1_1', 'conv2_1', 'conv3_1', 'conv4_1', 'conv5_1']
        model = models.vgg19(pretrained=False)
        model.load_state_dict(torch.load('pretrained-model/vgg19-dcbb9e9d.pth'))
        # 加载预训练的VGG19模型
        vgg19 = model.features  # 只使用features部分
        
        # 注册钩子来捕获特定层的输出
        self.content_layer = content_layer
        self.style_layers = style_layers
        self.features = {}
        
        # 注册前向钩子
        self.hooks = []
        for name, layer in vgg19.named_children():
            # 为内容层注册钩子
            if name == content_layer:
                layer.register_forward_hook(self.get_features(content_layer))
            
            # 为风格层注册钩子
            if name in style_layers:
                layer.register_forward_hook(self.get_features(name))
        
        self.model = vgg19
    
    def get_features(self, name):
        """创建钩子函数来捕获特征"""
        def hook(module, input, output):
            self.features[name] = output
        return hook
    
    def forward(self, x):
        # 清空特征字典
        self.features = {}
        
        # 前向传播
        self.model(x)
        
        return self.features

# ==================== 主函数 ====================

def neural_style_transfer(epoch):
    """执行神经风格迁移 - PyTorch版本"""
    print("=" * 60)
    print("神经风格迁移开始 - PyTorch版本")
    print("=" * 60)
    print("重要说明: 神经风格迁移优化的是生成图像的像素值，而不是预训练模型的参数!")
    print("预训练VGG19模型的权重在整个过程中保持不变。")
    print("=" * 60)
    
    # 检查GPU可用性
    print("检查GPU可用性...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"   ✓ 使用设备: {device}")
    
    # 确保输出目录存在
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. 加载图像
    print(f"1. 加载内容图像: {CONTENT_IMAGE_PATH}")
    content_image = load_image(CONTENT_IMAGE_PATH, target_size=(IMAGE_WIDTH, IMAGE_HEIGHT), device=device)
    
    print(f"2. 加载风格图像: {STYLE_IMAGE_PATH}")
    style_image = load_image(STYLE_IMAGE_PATH, target_size=(IMAGE_WIDTH, IMAGE_HEIGHT), device=device)
    
    # 2. 生成初始图像
    print("3. 生成初始噪声图像")
    generated_image = generate_noise_image(content_image)
    save_image(f"{OUTPUT_DIR}/raw_result.png", generated_image, device)
    # 3. 加载预训练模型并提取特征
    print("4. 加载预训练VGG19模型")
    feature_extractor = VGG19Features(content_layer=CONTENT_LAYER, style_layers=[layer[0] for layer in STYLE_LAYERS])
    feature_extractor = feature_extractor.to(device)
    feature_extractor.eval()  # 设置为评估模式，不更新权重
    
    
    
    # 4. 提取内容和风格特征
    print("5. 提取内容和风格特征")
    
    # 提取内容特征
    _ = feature_extractor(content_image)
    content_features = feature_extractor.features[CONTENT_LAYER].detach()
    
    # 提取风格特征
    _ = feature_extractor(style_image)
    style_features_dict = {}
    for layer_name, _ in STYLE_LAYERS:
        style_features_dict[layer_name] = feature_extractor.features[layer_name].detach()
    
    # 5. 设置优化器 - 优化生成图像的像素值
    print("6. 设置优化器")
    generated_image_var = generated_image.clone().requires_grad_(True)
    optimizer = optim.Adam([generated_image_var],
                       lr=LEARNING_RATE,           # 初始学习率，稍高以快速启动
                       betas=(0.85, 0.99), # 调整动量，加快响应与精细调整
                       weight_decay=1e-5) # 微小的正则化
    scheduler = CosineAnnealingLR(optimizer, T_max=epoch, eta_min=0.005)

    # 6. 训练循环
    print(f"7. 开始训练，共 {epoch} 次迭代")
    print("-" * 60)
    
    for i in range(epoch):
        optimizer.zero_grad()
        
        # 提取生成图像的特征
        _ = feature_extractor(generated_image_var)
        
        # 计算内容损失
        generated_content_features = feature_extractor.features[CONTENT_LAYER]
        content_loss = compute_content_loss(content_features, generated_content_features)
        
        # 计算风格损失
        style_loss = 0
        for layer_name, coeff in STYLE_LAYERS:
            
            generated_style_features = feature_extractor.features[layer_name]
            layer_style_loss = compute_style_loss(style_features_dict[layer_name], generated_style_features)
            style_loss += coeff * layer_style_loss
        
        # 计算总损失
        total_loss = compute_total_loss(content_loss, style_loss)
        
        # 反向传播
        total_loss.backward()
        optimizer.step()
        scheduler.step()  # 更新学习率
        # 打印进度
        if i % 50 == 0:
            print(f"迭代 {i:3d}: 总损失 = {total_loss.item()}, 内容损失 = {content_loss.item()}, 风格损失 = {style_loss.item()}")
            
            # 保存中间结果
            save_image(f"{OUTPUT_DIR}/iteration_{i}.png", generated_image_var, device)
    
    # 7. 保存最终结果
    print("-" * 60)
    print("8. 保存最终结果")
    final_output_path = f"{OUTPUT_DIR}/final_result.png"
    save_image(final_output_path, generated_image_var, device)
    
    print(f"最终结果已保存到: {final_output_path}")
    print("=" * 60)
    print("神经风格迁移完成!")
    print("=" * 60)
    
    return generated_image_var.detach().cpu()



# ==================== 主程序入口 ====================

if __name__ == "__main__":
    
    
    try:
        choice=1000
        choice = input("输入迭代次数（默认1000次）: ")
        # 获取图片高度
        height_input = input("输入图片高度（默认300）: ")
        IMAGE_HEIGHT = int(height_input) if height_input else 300

        # 获取图片宽度
        width_input = input("输入图片宽度（默认400）: ")
        IMAGE_WIDTH = int(width_input) if width_input else 400
        if choice.isdigit():
            choice = int(choice)
            if choice <= 0:
                print("迭代次数必须大于0")
                sys.exit(1)
        else:
            choice = 1000
        neural_style_transfer(choice)
        
    except KeyboardInterrupt:
        print("\n程序被用户中断")
    except Exception as e:
        print(f"发生错误: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n脚本执行完成!")
    
    # 显示结果图片路径
    if os.path.exists(f"{OUTPUT_DIR}/final_result.png"):
        print(f"完整结果: {OUTPUT_DIR}/final_result.png")
    if os.path.exists(f"{OUTPUT_DIR}/quick_result.png"):
        print(f"快速结果: {OUTPUT_DIR}/quick_result.png")
