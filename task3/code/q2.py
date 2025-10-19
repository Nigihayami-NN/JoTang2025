import torch
import imageio.v2 as imio
import os
import numpy as np

from model import CNN

model = CNN()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 加载模型参数，注意将文件名改为你训练时保存的模型文件名
#checkpoint=model.load_state_dict(torch.load("best_model.pt", weights_only=True))   保存的模型文件包含了整个训练状态，而不仅仅是模型参数
checkpoint=torch.load("best_model.pt", weights_only=True)
model.load_state_dict(checkpoint['model_state_dict'])

model.eval()

# TODO：获取 conv1 layer 的权重
conv_weights = model.conv1.weight.data  #直接通过层属性访问

os.makedirs("q2_filters", exist_ok=True)

for i in range(conv_weights.shape[0]):
    # TODO: 获取第 i 个卷积核
    f = conv_weights[i]  
    f = f.permute(1,2,0)    # 转换为 [H, W, C] 用于 RGB 保存,imwrite 需要 2D或3D（HWC 格式）
    # TODO: 将卷积核归一化到 [0, 255] 并转换为 uint8 类型
    f = ((f - f.min()) / (f.max() - f.min()) * 255).to(torch.uint8)
    

    imio.imwrite(f"q2_filters/filter_{i}.png", f)
