#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MobileStyleNet 训练脚本
功能：
  1. 从指定文件夹加载内容图片作为训练集
  2. 使用本地预训练 VGG19 作为损失网络
  3. 训练 MobileStyleNet 学习指定风格
  4. 实时绘制训练曲线
  5. 保存训练好的模型权重
  6. 记录加权损失与训练时间到 CSV
  7. 从 CSV 绘图保存
  8. Early Stopping（耐心值=5轮）
  9. 随机抽取图片测试生成帧率

用法：
  python train_mobile_style.py
  (交互式输入参数)
"""

import os
import sys
import time
import csv
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from pathlib import Path

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mobile_net import MobileNet

# ==================== 配置 ====================

VGG_MEAN = (0.485, 0.456, 0.406)
VGG_STD = (0.229, 0.224, 0.225)

# VGG19 层索引映射（features 模块中的索引）
VGG_LAYERS = {
    'conv1_1': 0, 'conv1_2': 2,
    'conv2_1': 5, 'conv2_2': 7,
    'conv3_1': 10, 'conv3_2': 12, 'conv3_3': 14, 'conv3_4': 16,
    'conv4_1': 19, 'conv4_2': 21, 'conv4_3': 23, 'conv4_4': 25,
    'conv5_1': 28, 'conv5_2': 30, 'conv5_3': 32, 'conv5_4': 34,
}

# 默认风格损失层（多层组合效果更好）
DEFAULT_STYLE_LAYERS = ['conv1_1', 'conv1_2','conv2_1', 'conv2_2','conv3_1', 'conv3_2','conv4_1', 'conv4_2','conv5_1','conv5_2']
# 默认内容损失层
DEFAULT_CONTENT_LAYER = 'conv4_2'

# Early Stopping 参数
EARLY_STOP_PATIENCE = 10
MAX_EPOCHS = 100

# FPS 测试参数
FPS_TEST_NUM_SAMPLES = 20


# ==================== 数据集 ====================

class ImageFolderDataset(Dataset):
    """从文件夹加载图片的数据集"""
    
    def __init__(self, folder_path, img_size=256):
        self.img_size = img_size
        self.image_paths = []
        
        # 支持的图片格式
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        
        # 递归查找所有图片
        folder = Path(folder_path)
        for ext in valid_extensions:
            self.image_paths.extend(folder.rglob(f'*{ext}'))
            
        
        if len(self.image_paths) == 0:
            raise RuntimeError(f"在 {folder_path} 中未找到任何图片文件")
        
        print(f"  找到 {len(self.image_paths)} 张图片")
        
        # 预处理：resize + 归一化到 VGG 输入范围
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(VGG_MEAN, VGG_STD),
        ])
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            img = Image.open(img_path).convert('RGB')
            img_tensor = self.transform(img)
            return img_tensor
        except Exception as e:
            print(f"  警告：无法加载图片 {img_path}，跳过。错误：{e}")
            # 返回下一张
            return self.__getitem__((idx + 1) % len(self))


# ==================== VGG 特征提取器 ====================

class VGG19FeatureExtractor(nn.Module):
    """
    从预训练 VGG19 中提取指定层特征的模块
    权重被冻结，不参与训练
    """
    
    def __init__(self, vgg_path=None):
        super().__init__()
        
        # 加载 VGG19
        if vgg_path and os.path.exists(vgg_path):
            print(f"  从本地加载 VGG19 权重: {vgg_path}")
            vgg = models.vgg19(pretrained=False)
            vgg.load_state_dict(torch.load(vgg_path, map_location='cpu', weights_only=True))
        else:
            print("  从 torchvision 下载 VGG19 预训练权重...")
            vgg = models.vgg19(pretrained=True)
        
        # 只使用 features 部分（卷积层），不要全连接层
        self.features = vgg.features
        
        # 冻结所有参数
        for param in self.features.parameters():
            param.requires_grad = False
        
        self.eval()
    
    def forward(self, x, layer_names):
        """
        前向传播到指定层，返回各层特征
        
        参数:
            x: 输入图像 (N, 3, H, W)
            layer_names: 需要提取的层名列表，如 ['conv1_1', 'conv2_1', ...]
        
        返回:
            features: dict, {layer_name: feature_tensor}
        """
        # 将层名转换为索引
        target_indices = set()
        for name in layer_names:
            if name in VGG_LAYERS:
                target_indices.add(VGG_LAYERS[name])
        
        max_idx = max(target_indices) if target_indices else 0
        
        features = {}
        x_out = x
        
        # 逐层前向传播，直到达到最大索引
        for idx, layer in enumerate(self.features.named_children()):
            name, module = layer
            x_out = module(x_out)
            
            # 检查当前层是否是我们需要的
            for layer_name, layer_idx in VGG_LAYERS.items():
                if layer_idx == idx and layer_name in layer_names:
                    features[layer_name] = x_out
            
            if idx >= max_idx:
                break
        
        return features


# ==================== 损失函数 ====================

def gram_matrix(features):
    """计算 Gram 矩阵"""
    N, C, H, W = features.size()
    features_flat = features.view(N, C, H * W)
    gram = torch.bmm(features_flat, features_flat.transpose(1, 2))
    return gram / (C * H * W)


class StyleTransferLoss:
    """
    风格迁移损失计算
    包含内容损失和风格损失
    """
    
    def __init__(self, style_img_tensor, content_layers, style_layers, 
                 style_weight=1e6, content_weight=1.0, device='cuda'):
        self.device = device
        self.content_layers = content_layers
        self.style_layers = style_layers
        self.style_weight = style_weight
        self.content_weight = content_weight
        
        # 提取风格图的特征（只做一次）
        print("  提取风格图特征...")
        self.vgg = VGG19FeatureExtractor().to(device)
        self.vgg.eval()
        
        with torch.no_grad():
            style_features = self.vgg(style_img_tensor, style_layers)
            self.style_grams = {}
            for name in style_layers:
                if name in style_features:
                    gram = gram_matrix(style_features[name])
                    self.style_grams[name] = gram
                    #print(f"Style layer {name}: feature shape={style_features[name].shape}, gram shape={gram.shape}")
        print("  风格特征提取完成")
    
    def __call__(self, stylized_img, content_img):
        """
        计算总损失
        
        参数:
            stylized_img: 风格化后的图像 (N, 3, H, W)
            content_img: 原始内容图像 (N, 3, H, W)
        
        返回:
            total_loss, content_loss, style_loss
        """
        # 提取风格化图的特征
        all_layers = list(set(self.content_layers + self.style_layers))
        stylized_features = self.vgg(stylized_img, all_layers)
        
        # 提取内容图的特征（只提取内容层）
        content_features = self.vgg(content_img, self.content_layers)
        
        # 计算内容损失
        content_loss = 0.0
        for name in self.content_layers:
            if name in stylized_features and name in content_features:
                content_loss += F.mse_loss(
                    stylized_features[name], 
                    content_features[name]
                )
        
        # 计算风格损失
        style_loss = 0.0
        for name in self.style_layers:
            if name in stylized_features and name in self.style_grams:
                stylized_gram = gram_matrix(stylized_features[name])
                current_loss = F.mse_loss(
                    stylized_gram, 
                    self.style_grams[name].expand_as(stylized_gram)
                )
                style_loss += current_loss
                #print(f"Layer {name}: stylized_gram shape={stylized_gram.shape}, loss={current_loss.item()}")
        # 总损失
        total_loss = self.content_weight * content_loss + self.style_weight * style_loss
        
        return total_loss, content_loss, style_loss


# ==================== CSV 记录 ====================

def save_epoch_to_csv(csv_path, epoch, avg_total, avg_content_raw, avg_content_weighted,
                      avg_style_raw, avg_style_weighted, epoch_time_s):
    """将每轮训练数据追加写入 CSV 文件"""
    file_exists = os.path.isfile(csv_path)
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                'epoch', 'avg_total_loss', 'avg_content_raw', 'avg_content_weighted',
                'avg_style_raw', 'avg_style_weighted', 'epoch_time_s'
            ])
        writer.writerow([
            epoch, f'{avg_total:.6f}', f'{avg_content_raw:.6f}', f'{avg_content_weighted:.6f}',
            f'{avg_style_raw:.6f}', f'{avg_style_weighted:.6f}', f'{epoch_time_s:.2f}'
        ])


def plot_metrics_from_csv(csv_path, output_dir):
    """从 CSV 读取数据并绘制加权损失曲线与每轮耗时"""
    if not os.path.isfile(csv_path):
        print(f"  CSV 文件不存在: {csv_path}，跳过绘图")
        return
    
    epochs = []
    avg_total = []
    avg_content_weighted = []
    avg_style_weighted = []
    epoch_time = []
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row['epoch']))
            avg_total.append(float(row['avg_total_loss']))
            avg_content_weighted.append(float(row['avg_content_weighted']))
            avg_style_weighted.append(float(row['avg_style_weighted']))
            epoch_time.append(float(row['epoch_time_s']))
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # 左图：加权损失曲线
    ax1.plot(epochs, avg_total, 'r-o', label='Total Loss', markersize=4)
    ax1.plot(epochs, avg_content_weighted, 'g-o', label='Content Loss × Weight', markersize=4)
    ax1.plot(epochs, avg_style_weighted, 'b-o', label='Style Loss × Weight', markersize=4)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Weighted Loss')
    ax1.set_title('Training Loss (Weighted) per Epoch')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 右图：每轮耗时
    ax2.bar(epochs, epoch_time, color='purple', alpha=0.7, width=0.6)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Time (s)')
    ax2.set_title('Training Time per Epoch')
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    metrics_path = os.path.join(output_dir, 'training_metrics.png')
    fig.savefig(metrics_path, dpi=150, bbox_inches='tight')
    print(f"训练指标图已保存到: {metrics_path}")
    plt.close(fig)


# ==================== FPS 测试 ====================

def test_fps(model, content_folder, img_size=256, num_samples=FPS_TEST_NUM_SAMPLES, device='cpu'):
    """
    从内容图片文件夹中随机抽取图片，测试模型生成帧率
    
    返回:
        avg_fps: 平均每秒处理帧数
    """
    print("\n" + "=" * 60)
    print("FPS 测试：随机抽取图片测试生成帧率")
    print("=" * 60)
    
    # 收集所有图片路径
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    all_paths = []
    folder = Path(content_folder)
    for ext in valid_extensions:
        all_paths.extend(list(folder.rglob(f'*{ext}')))
    
    if len(all_paths) == 0:
        print("  内容文件夹中无图片，跳过 FPS 测试")
        return 0.0
    
    # 随机抽取
    num_samples = min(num_samples, len(all_paths))
    sampled_paths = random.sample(all_paths, num_samples)
    print(f"  从 {len(all_paths)} 张图片中随机抽取 {num_samples} 张进行测试")
    
    # 图像预处理
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(VGG_MEAN, VGG_STD),
    ])
    
    model.eval()
    model.to(device)
    
    total_time = 0.0
    valid_count = 0
    
    with torch.no_grad():
        for img_path in sampled_paths:
            try:
                img = Image.open(img_path).convert('RGB')
                img_tensor = transform(img).unsqueeze(0).to(device)
                
                # 预热一次（确保 GPU 异步操作完成）
                _ = model(img_tensor)
                if device == 'cuda':
                    torch.cuda.synchronize()
                
                # 计时推理
                start_time = time.time()
                _ = model(img_tensor)
                if device == 'cuda':
                    torch.cuda.synchronize()
                elapsed = time.time() - start_time
                
                total_time += elapsed
                valid_count += 1
            except Exception as e:
                print(f"  警告：处理图片 {img_path} 时出错: {e}")
                continue
    
    if valid_count == 0:
        print("  没有有效图片，跳过 FPS 测试")
        return 0.0
    
    avg_fps = valid_count / total_time if total_time > 0 else 0.0
    print(f"  测试完成：{valid_count} 张图片，总耗时 {total_time:.4f}s，平均 FPS = {avg_fps:.2f}")
    
    # 将 FPS 结果追加到 CSV
    csv_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            'MobileStyleNet', 'training_log.csv')
    if os.path.isfile(csv_path):
        with open(csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([])
            writer.writerow(['FPS Test', f'{num_samples} samples', f'{valid_count} valid',
                             f'{total_time:.4f}s total', f'{avg_fps:.2f} FPS'])
    
    return avg_fps


# ==================== 训练函数 ====================

def train_mobile_style(content_folder, style_path, output_path, 
                        img_size=256, batch_size=8, epochs=5, 
                        lr=1e-3, style_weight=1e6, content_weight=1.0,
                        vgg_path=None, device='cuda'):
    """
    训练 MobileStyleNet
    
    参数:
        content_folder: 内容图片文件夹路径
        style_path: 风格图片路径
        output_path: 模型保存路径
        img_size: 训练图像尺寸
        batch_size: 批次大小
        epochs: 训练轮数（作为最大轮数，实际使用 Early Stopping）
        lr: 学习率
        style_weight: 风格损失权重
        content_weight: 内容损失权重
        vgg_path: 本地 VGG19 权重路径
        device: 训练设备
    """
    
    print("=" * 60)
    print("MobileStyleNet 训练开始")
    print("=" * 60)
    print(f"内容图片文件夹: {content_folder}")
    print(f"风格图片: {style_path}")
    print(f"图像尺寸: {img_size}×{img_size}")
    print(f"Batch size: {batch_size}")
    print(f"最大 Epochs: {epochs} (Early Stopping 耐心值={EARLY_STOP_PATIENCE})")
    print(f"学习率: {lr}")
    print(f"风格权重: {style_weight}")
    print(f"内容权重: {content_weight}")
    print(f"设备: {device}")
    print("=" * 60)
    
    # 1. 加载风格图
    print("\n[1/6] 加载风格图...")
    style_img = Image.open(style_path).convert('RGB')
    style_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(VGG_MEAN, VGG_STD),
    ])
    style_tensor = style_transform(style_img).unsqueeze(0).to(device)
    print(f"  风格图: {style_path}")
    
    # 2. 加载内容数据集
    print("\n[2/6] 加载内容数据集...")
    dataset = ImageFolderDataset(content_folder, img_size)
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=0,  # Windows 下 num_workers=0 更稳定
        drop_last=True,
        pin_memory=(device == 'cuda')
    )
    print(f"  数据集大小: {len(dataset)} 张图片, {len(dataloader)} 个 batch")
    
    # 3. 初始化模型
    print("\n[3/6] 初始化 MobileStyleNet...")
    model = MobileNet().to(device)
    print(f"  模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 4. 初始化损失计算器
    print("\n[4/6] 初始化损失网络 (VGG19)...")
    content_layers = [DEFAULT_CONTENT_LAYER]
    style_layers = DEFAULT_STYLE_LAYERS
    
    loss_fn = StyleTransferLoss(
        style_img_tensor=style_tensor,
        content_layers=content_layers,
        style_layers=style_layers,
        style_weight=style_weight,
        content_weight=content_weight,
        device=device
    )
    
    # 5. 设置优化器
    print("\n[5/6] 设置优化器...")
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(dataloader), eta_min=lr * 0.1)
    
    # 6. 训练循环
    print("\n[6/6] 开始训练...")
    print("-" * 60)
    
    # 记录损失历史
    history = {
        'total': [], 'content': [], 'style': [],
        'epoch_total': [], 'epoch_content': [], 'epoch_style': []
    }
    
    # 设置绘图
    plt.ion()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 显示风格图
    style_display = style_img.resize((img_size, img_size))
    axes[0].imshow(style_display)
    axes[0].set_title('Style Image', fontsize=12)
    axes[0].axis('off')
    
    ax_loss = axes[1]
    ax_loss.set_xlabel('Iteration')
    ax_loss.set_ylabel('Loss')
    ax_loss.set_title('Training Loss Curve', fontsize=12)
    ax_loss.grid(True, alpha=0.3)
    
    lines_total, = ax_loss.plot([], [], 'r-', label='Total Loss', linewidth=1)
    lines_content, = ax_loss.plot([], [], 'g-', label='Content Loss', linewidth=0.8, alpha=0.7)
    lines_style, = ax_loss.plot([], [], 'b-', label='Style Loss', linewidth=0.8, alpha=0.7)
    ax_loss.legend()
    
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(0.1)
    
    global_step = 0
    best_total_loss = float('inf')
    
    # Early Stopping 状态
    epochs_without_improvement = 0
    actual_epochs_completed = 0
    
    # CSV 文件路径
    csv_path = os.path.join(os.path.dirname(output_path), 'training_log.csv')
    # 清空旧 CSV（如果存在）
    if os.path.isfile(csv_path):
        os.remove(csv_path)
    
    try:
        for epoch in range(epochs):
            model.train()
            epoch_start_time = time.time()
            epoch_total_loss = 0.0
            epoch_content_loss = 0.0
            epoch_style_loss = 0.0
            num_batches = 0
            
            for batch_idx, content_batch in enumerate(dataloader):
                content_batch = content_batch.to(device)
                
                # 前向传播
                stylized_batch = model(content_batch)
                
                # 计算损失
                total_loss, content_loss, style_loss = loss_fn(stylized_batch, content_batch)
                
                # 反向传播
                optimizer.zero_grad()
                total_loss.backward()
                optimizer.step()
                scheduler.step()
                
                # 记录损失
                total_val = total_loss.item()
                content_val = content_loss.item()
                style_val = style_loss.item()
                
                history['total'].append(total_val)
                history['content'].append(content_val)
                history['style'].append(style_val * style_weight)  # 放大风格损失以便观察
                
                epoch_total_loss += total_val
                epoch_content_loss += content_val
                epoch_style_loss += style_val
                num_batches += 1
                
                # 更新曲线
                if global_step % 10 == 0:
                    x_data = list(range(len(history['total'])))
                    lines_total.set_data(x_data, history['total'])
                    lines_content.set_data(x_data, history['content'])
                    lines_style.set_data(x_data, history['style'])  
                    ax_loss.relim()
                    ax_loss.autoscale_view()
                    plt.pause(0.001)
                
                # 打印进度
                if global_step % 50 == 0:
                    print(f"  Epoch {epoch+1}/{epochs} | Step {global_step:5d} | "
                          f"Total: {total_val:.2f} | Content: {content_val:.4f} | "
                          f"Style: {style_val * style_weight:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")
                
                global_step += 1
            
            # Epoch 结束
            epoch_end_time = time.time()
            epoch_time_s = epoch_end_time - epoch_start_time
            actual_epochs_completed += 1
            
            avg_total = epoch_total_loss / num_batches
            avg_content = epoch_content_loss / num_batches
            avg_style = epoch_style_loss / num_batches
            
            # 计算加权损失
            avg_content_weighted = avg_content * content_weight
            avg_style_weighted = avg_style * style_weight
            
            history['epoch_total'].append(avg_total)
            history['epoch_content'].append(avg_content)
            history['epoch_style'].append(avg_style)
            
            # 写入 CSV
            save_epoch_to_csv(
                csv_path, epoch + 1,
                avg_total, avg_content, avg_content_weighted,
                avg_style, avg_style_weighted, epoch_time_s
            )
            
            print(f"\n  >>> Epoch {epoch+1}/{epochs} 完成 | "
                  f"Avg Total: {avg_total:.2f} | "
                  f"Avg Content: {avg_content:.4f} | "
                  f"Avg Style: {avg_style:.2f} | "
                  f"Time: {epoch_time_s:.2f}s\n")
            
            # 保存最佳模型 + Early Stopping 判断
            # Early Stopping：监控最佳（最小）损失值，若连续 patience 轮未出现新的最小值则停止
            if avg_total < best_total_loss:
                best_total_loss = avg_total
                epochs_without_improvement = 0
                torch.save(model.state_dict(), output_path)
                print(f"  >>> 保存最佳模型到 {output_path} (当前最佳损失: {best_total_loss:.4f})\n")
            else:
                epochs_without_improvement += 1
                print(f"  >>> 最佳损失 {best_total_loss:.4f} 已 {epochs_without_improvement}/{EARLY_STOP_PATIENCE} 轮未更新\n")
                # 也保存最新模型
                base, ext = os.path.splitext(output_path)
                latest_path = f"{base}_latest{ext}"
                torch.save(model.state_dict(), latest_path)
                
                # Early Stopping 检查
                if epochs_without_improvement >= EARLY_STOP_PATIENCE:
                    print(f"\n  >>> Early Stopping 触发！最佳损失 {best_total_loss:.4f} 已连续 {EARLY_STOP_PATIENCE} 轮未更新，停止训练。\n")
                    break
    
    except KeyboardInterrupt:
        print("\n\n训练被用户中断，保存当前模型...")
        torch.save(model.state_dict(), output_path.replace('.pth', '_interrupted.pth'))
        print(f"  模型已保存")
    
    finally:
        # 保存最终模型
        if not os.path.exists(output_path):
            torch.save(model.state_dict(), output_path)
            print(f"\n最终模型已保存到: {output_path}")
        
        # 保存损失曲线图
        plt.ioff()
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        ax2.plot(history['total'], 'r-', label='Total Loss', alpha=0.5, linewidth=0.5)
        ax2.plot(history['content'], 'g-', label='Content Loss', alpha=0.5, linewidth=0.5)
        ax2.plot(history['style'], 'b-', label='Style Loss', alpha=0.5, linewidth=0.5)
        
        # 叠加 epoch 平均
        if len(history['epoch_total']) > 0:
            epoch_steps = [len(history['total']) // len(history['epoch_total']) * (i+1) 
                          for i in range(len(history['epoch_total']))]
            ax2.plot(epoch_steps, history['epoch_total'], 'r-o', label='Avg Total (Epoch)', markersize=4)
            ax2.plot(epoch_steps, history['epoch_content'], 'g-o', label='Avg Content (Epoch)', markersize=4)
            ax2.plot(epoch_steps, history['epoch_style'], 'b-o', label='Avg Style (Epoch)', markersize=4)
        
        ax2.set_xlabel('Iteration')
        ax2.set_ylabel('Loss')
        ax2.set_title('MobileStyleNet Training Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        curve_path = os.path.join(os.path.dirname(output_path), 'training_curve.png')
        fig2.savefig(curve_path, dpi=150, bbox_inches='tight')
        print(f"训练曲线已保存到: {curve_path}")
        
        plt.close(fig2)
        
        # 从 CSV 绘制加权损失与耗时图
        plot_metrics_from_csv(csv_path, os.path.dirname(output_path))
        
        # FPS 测试
        print("\n" + "=" * 60)
        print("开始 FPS 测试...")
        print("=" * 60)
        test_fps(model, content_folder, img_size, FPS_TEST_NUM_SAMPLES, device)
        
        plt.show()
    
    print("\n" + "=" * 60)
    print("训练完成!")
    print(f"实际完成轮次: {actual_epochs_completed}/{epochs}")
    print("=" * 60)
    
    return model


# ==================== 交互式主函数 ====================

def main():
    print("=" * 60)
    print("  MobileStyleNet 训练脚本")
    print("  电脑训练 → 手机部署")
    print("=" * 60)
    print()
    
    # 1. 内容图片文件夹
    default_content = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'val2017')
    content_folder = input(f"请输入内容图片文件夹路径 [默认: {default_content}]: ").strip()
    if not content_folder:
        content_folder = default_content
    while not os.path.isdir(content_folder):
        print(f"❌ 文件夹不存在: {content_folder}")
        content_folder = input(f"请重新输入内容图片文件夹路径: ").strip()
        if not content_folder:
            content_folder = default_content
            if os.path.isdir(content_folder):
                break
    
    # 2. 风格图片路径
    default_style = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                                 'images', 'monet.jpg')
    style_path = input(f"请输入风格图片路径 [默认: {default_style}]: ").strip()
    if not style_path:
        style_path = default_style
    while not os.path.isfile(style_path):
        print(f"❌ 文件不存在: {style_path}")
        style_path = input(f"请重新输入风格图片路径: ").strip()
        if not style_path:
            style_path = default_style
            if os.path.isfile(style_path):
                break
    
    # 3. 模型保存路径
    default_output = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'my_style.pth')
    output_path = input(f"请输入模型保存路径 [默认: {default_output}]: ").strip()
    if not output_path:
        output_path = default_output
    
    # 4. 训练参数
    print("\n--- 训练参数设置 (直接回车使用默认值) ---")
    
    img_size_str = input(f"训练图像尺寸 [默认: 256]: ").strip()
    img_size = int(img_size_str) if img_size_str.isdigit() else 256
    
    batch_size_str = input(f"Batch size [默认: 8]: ").strip()
    batch_size = int(batch_size_str) if batch_size_str.isdigit() else 8
    
    epochs_str = input(f"最大训练轮数 (Early Stopping 耐心值={EARLY_STOP_PATIENCE}) [默认: 10]: ").strip()
    epochs = int(epochs_str) if epochs_str.isdigit() else 5
    
    lr_str = input(f"学习率 [默认: 0.001]: ").strip()
    lr = float(lr_str) if lr_str else 0.001
    
    style_weight_str = input(f"风格损失权重 [默认: 10000]: ").strip()
    style_weight = float(style_weight_str) if style_weight_str else 10000.0
    
    # 5. VGG 模型路径
    default_vgg = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               'pretrained-model', 'vgg19-dcbb9e9d.pth')
    vgg_path = input(f"VGG19 权重路径 (留空自动下载) [默认: {default_vgg}]: ").strip()
    if not vgg_path:
        if os.path.exists(default_vgg):
            vgg_path = default_vgg
        else:
            vgg_path = None
    
    # 6. 设备选择
    cpu_choice = input(f"是否强制使用 CPU? (y/n, 回车自动选择) [默认: n]: ").strip().lower()
    if cpu_choice in ('y', 'yes'):
        device = 'cpu'
    else:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print()
    print("=" * 60)
    print("训练配置确认:")
    print(f"  内容文件夹: {content_folder}")
    print(f"  风格图片: {style_path}")
    print(f"  模型保存: {output_path}")
    print(f"  图像尺寸: {img_size}×{img_size}")
    print(f"  Batch size: {batch_size}")
    print(f"  最大 Epochs: {epochs} (Early Stopping 耐心值={EARLY_STOP_PATIENCE})")
    print(f"  学习率: {lr}")
    print(f"  风格权重: {style_weight}")
    print(f"  设备: {device}")
    print("=" * 60)
    print()
    
    confirm = input("开始训练? (y/n) [默认: y]: ").strip().lower()
    if confirm in ('n', 'no'):
        print("训练已取消")
        return
    
    # 开始训练
    train_mobile_style(
        content_folder=content_folder,
        style_path=style_path,
        output_path=output_path,
        img_size=img_size,
        batch_size=batch_size,
        epochs=epochs,
        lr=lr,
        style_weight=style_weight,
        content_weight=1.0,
        vgg_path=vgg_path,
        device=device
    )


if __name__ == '__main__':
    main()
