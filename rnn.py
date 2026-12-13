# -*- coding: utf-8 -*-
"""
RNN 训练 MNIST —— 循环神经网络入门

【和 CNN 的区别】
    CNN: 把图片看成 28x28 的二维网格，用卷积核找局部特征
    RNN: 把图片看成 28 个时间步的序列，每步读一行（28 个像素），
         边读边记住之前看到的内容（隐藏状态 h），最后判断数字

    一张 28x28 的图片 = 序列长度 28，每个时间步输入 28 维
    就像"从上往下扫描这张图"，RNN 扫完最后一行才回答是几

【运行】
    双击 run_rnn.bat
    或: conda activate DSAC2.0 && python rnn.py
"""

import os
import time

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# =========================
# 0. 配置
# =========================
torch.manual_seed(42)      # 固定随机种子，结果可复现

EPOCHS = 5
BATCH_SIZE = 64
LR = 0.001
HIDDEN_SIZE = 128          # 隐藏状态的维度，越大越强也越慢
SEQ_LEN = 28               # 序列长度 = 图片行数
INPUT_SIZE = 28            # 每个时间步的输入维度 = 图片列数

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# 1. 加载数据（复用本地 MNIST，不联网）
# =========================
DATA_ROOT = "./data"
_need = os.path.join(DATA_ROOT, "MNIST", "raw", "train-images-idx3-ubyte")
if not os.path.exists(_need):
    print("=" * 50)
    print("本地没有 MNIST 数据，请先运行:")
    print("    python download_mnist.py --tool urllib")
    print("=" * 50)
    raise SystemExit(1)

# 注意：这里不做 Normalize 的复杂处理，ToTensor 已把像素缩放到 [0,1]
# 但为了和 cnn.py 保持一致、收敛更稳，仍然用同样的均值方差
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])

train_dataset = torchvision.datasets.MNIST(
    root=DATA_ROOT, train=True, download=False, transform=transform)
test_dataset = torchvision.datasets.MNIST(
    root=DATA_ROOT, train=False, download=False, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# =========================
# 2. 定义 RNN 模型
# =========================
class RNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()

        # 核心：循环层。它会在 28 个时间步上反复调用
        # batch_first=True 表示输入形状是 (batch, 序列长度, 特征维度)
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,  #它表示隐藏状态的维度为 128。h
            num_layers=1,  #表示只有一层 RNN。
            batch_first=True, #SEQ_LEN=28：序列长度为 28。(batch, sequence_length, input_size)
        )

        # 读完整段序列后，用最后时刻的隐藏状态做分类
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # 进来的是图片 (batch, 1, 28, 28)
        # 先去掉通道维 -> (batch, 28, 28)
        # 也就是 28 个时间步，每步 28 个数字
        x = x.squeeze(1)

        # out: 每个时间步的输出 (batch, 28, hidden_size)
        # h_n: 最后一个时间步的隐藏状态 (1, batch, hidden_size)
        out, h_n = self.rnn(x)  #序列长度（28 个时间步）一个时间步有28个特征数

        # 用最后时刻的隐藏状态去分类（它"看完了整张图"）
        # h_n[-1] 取最后一层的状态 -> (batch, hidden_size)
        logits = self.fc(h_n[-1])
        return logits


model = RNN(INPUT_SIZE, HIDDEN_SIZE, 10).to(DEVICE)

# 参观一下模型有多少参数
total_params = sum(p.numel() for p in model.parameters())
print("当前运行设备：", DEVICE)
print(f"模型参数量：{total_params:,}")

# =========================
# 3. 损失函数和优化器
# =========================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)


# =========================
# 4. 评估函数
# =========================
def evaluate(loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100.0 * correct / total


# =========================
# 5. 训练
# =========================
print("=" * 46)
start = time.time()

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()          # 清空梯度
        outputs = model(images)        # 前向
        loss = criterion(outputs, labels)  # 算损失
        loss.backward()                # 反向
        optimizer.step()               # 更新

        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)
    acc = evaluate(test_loader)

    print(f"Epoch [{epoch+1}/{EPOCHS}]  "
          f"Loss: {avg_loss:.4f}  "
          f"准确率: {acc:.2f}%  "
          f"用时: {time.time()-start:.0f}s")

# =========================
# 6. 最终测试
# =========================
accuracy = evaluate(test_loader)

print("=" * 46)
print(f"测试集准确率：{accuracy:.2f}%")
print("=" * 46)
print()
print("对比参考：")
print("  CNN  约 98.9%  （用卷积看局部空间结构）")
print("  RNN  约 96~97% （按行逐行扫描）")
print()
print("RNN 比 CNN 低是正常的：卷积天生适合图像，")
print("RNN 更擅长文本、语音、时间序列这类有先后顺序的数据。")
