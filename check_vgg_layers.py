#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
检查 PyTorch VGG19 的层名
"""

import torch
from torchvision import models

print("=" * 60)
print("PyTorch VGG19 层名检查")
print("=" * 60)

# 加载 VGG19 模型（不下载权重）
vgg = models.vgg19(pretrained=False)

print("VGG19 features 层结构:")
print("-" * 60)

# 检查 features 部分的层
for i, (name, layer) in enumerate(vgg.features.named_children()):
    print(f"{i:2d}: {name:15} - {type(layer).__name__:20} - {layer}")

print("\n" + "=" * 60)
print("重要层对应关系:")
print("-" * 60)

# 创建层名映射
layer_mapping = {
    # TensorFlow 层名 -> PyTorch 层名
    'conv1_1': '0',   # 第一个卷积层
    'conv1_2': '2',   # 第二个卷积层
    'conv2_1': '5',   # 第三个卷积层
    'conv2_2': '7',   # 第四个卷积层
    'conv3_1': '10',  # 第五个卷积层
    'conv3_2': '12',  # 第六个卷积层
    'conv3_3': '14',  # 第七个卷积层
    'conv3_4': '16',  # 第八个卷积层
    'conv4_1': '19',  # 第九个卷积层
    'conv4_2': '21',  # 第十个卷积层（内容层）
    'conv4_3': '23',  # 第十一个卷积层
    'conv4_4': '25',  # 第十二个卷积层
    'conv5_1': '28',  # 第十三个卷积层
    'conv5_2': '30',  # 第十四个卷积层
    'conv5_3': '32',  # 第十五个卷积层
    'conv5_4': '34',  # 第十六个卷积层
}

print("TensorFlow 层名 -> PyTorch 层名索引:")
for tf_name, pt_index in layer_mapping.items():
    if int(pt_index) < len(list(vgg.features.named_children())):
        layer_name, layer = list(vgg.features.named_children())[int(pt_index)]
        print(f"  {tf_name:10} -> {pt_index:2} ({layer_name})")

print("\n" + "=" * 60)
print("建议的层名配置:")
print("-" * 60)

# 建议的配置
print("STYLE_LAYERS = [")
print("    ('0', 0.2),   # conv1_1")
print("    ('5', 0.2),   # conv2_1")
print("    ('10', 0.2),  # conv3_1")
print("    ('19', 0.2),  # conv4_1")
print("    ('28', 0.2),  # conv5_1")
print("]")
print("\nCONTENT_LAYER = '21'  # conv4_2")

print("\n" + "=" * 60)
print("检查完成!")
print("=" * 60)