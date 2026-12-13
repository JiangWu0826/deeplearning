# -*- coding: utf-8 -*-
"""
Transformer 训练 MNIST —— 注意力机制的入门

【Transformer 和 RNN/LSTM 有什么不同】

    RNN / LSTM: 一次一个，按顺序读
        # 读第1个 -> 读第2个 -> 读第3个 ...
        # 必须等前一个算完，才能算下一个（无法并行）
        # 序列一长，前面就忘了

    Transformer: 一次性把全部输入都摊开，每个位置直接"看"所有位置
        # 28 个位置同时计算（可以并行）
        # 每个位置自己决定要重点关注哪几个位置（这就是"注意力"）
        # 距离再远，也是"一步就能看到"

    这个能力叫 self-attention（自注意力/自关注）。


【一句话理解注意力】

    看一张手写数字图，你判断它是"7"的时候，
    是看最上面那一横 + 右下方那一撇。
    你会自动把注意力放在这两个区域，忽略其他位置。

    Transformer 做的事一模一样，只是它用数字自动算出"该看哪里"。


【为什么做成"注意力"】

    传统做法要给每个位置分配固定的权重，比如"只看附近 3 个像素"。
    Transformer 不预先设定，它让模型自己学：
        "为了认出数字 7，我应该重点看哪些位置？"

    这个"该看哪里"就是注意力权重（attention weights），
    是训练中自动学出来的，不是人写死的。


【运行】
    双击 run_transformer.bat
    或: conda activate DSAC2.0 && python transformer_mnist.py
"""

import math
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
torch.manual_seed(42)

EPOCHS = 8
BATCH_SIZE = 64
LR = 0.001        # 小数据集上 Transformer 用固定学习率就够

# Transformer 的核心超参数（这些数字都必须是"搭配"的）
D_MODEL = 64        # 每个位置被编码成多少维的向量
NHEAD = 4           # 注意力头数量，D_MODEL 必须能被它整除 (64/4=16)
NUM_LAYERS = 2      # 叠几层 Transformer Encoder
DIM_FEEDFORWARD = 128   # 前馈网络的中间维度
DROPOUT = 0.1

# MNIST 图片 28x28，我们把它切成小块，每块变成序列里的一个"词"
# 这和 Vision Transformer (ViT) 的做法一样
PATCH_SIZE = 4            # 每块 4x4 像素
N_PATCHES = (28 // PATCH_SIZE) ** 2    # 49 个块
PATCH_DIM = PATCH_SIZE * PATCH_SIZE    # 每个块的像素数 = 16

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# 1. 加载数据（复用本地 MNIST）
# =========================
DATA_ROOT = "./data"
_need = os.path.join(DATA_ROOT, "MNIST", "raw", "train-images-idx3-ubyte")
if not os.path.exists(_need):
    print("=" * 50)
    print("本地没有 MNIST 数据，请先运行:")
    print("    python download_mnist.py --tool urllib")
    print("=" * 50)
    raise SystemExit(1)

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
# 2. Transformer 模型
# =========================
class TransformerMNIST(nn.Module):
    def __init__(self):
        super().__init__()

        # --- 第 1 步: 把图片切成小块，每块变成一个向量 ---
        # 一个 4x4 的块本来有 16 个像素，用线性层升到 D_MODEL 维
        # 这样每个"块"就变成了一个向量，49 个块 = 49 个向量 = 一个序列
        self.patch_embed = nn.Linear(PATCH_DIM, D_MODEL)

        # --- 第 2 步: 位置编码 ---
        # 注意力本身不关心顺序（所有位置平权），
        # 但图片的块是有位置关系的，必须告诉模型"你是第几个块"
        # 用可学习的位置向量，训练时自己学出来
        self.pos_embed = nn.Parameter(torch.zeros(1, N_PATCHES, D_MODEL))

        # --- 第 3 步: Transformer Encoder ---
        # 这是核心。每一层做两件事:
        #   1. 多头自注意力: 每个块去看其他所有块，决定关注谁
        #   2. 前馈网络: 对每个块单独做一次非线性变换
        # 再加残差连接和 LayerNorm
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=NHEAD,
            dim_feedforward=DIM_FEEDFORWARD,
            dropout=DROPOUT,
            batch_first=True,      # 输入形状 (batch, 序列长, 特征维)
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=NUM_LAYERS,
        )

        # --- 第 4 步: 分类头 ---
        self.norm = nn.LayerNorm(D_MODEL)
        self.fc = nn.Linear(D_MODEL, 10)

    def forward(self, x):
        # x: (batch, 1, 28, 28)

        # --- 切块 ---
        # 用 unfold 把 28x28 切成 7x7 个 4x4 的块
        # 结果形状: (batch, 1, 49, 16)  ->  49 个块，每块 16 个像素
        x = x.unfold(2, PATCH_SIZE, PATCH_SIZE) \
             .unfold(3, PATCH_SIZE, PATCH_SIZE)
        # 现在形状: (batch, 1, 7, 7, 4, 4)

        # 把 7x7 拉平为 49 个块，把 4x4 拉平为 16 个像素
        x = x.reshape(x.size(0), -1, PATCH_DIM)
        # -> (batch, 49, 16)

        # --- 把每个块变成一个向量 ---
        x = self.patch_embed(x)
        # -> (batch, 49, 64)   64 就是 D_MODEL

        # --- 加上位置信息 ---
        x = x + self.pos_embed

        # --- 过 Transformer ---
        # 每个块都会和其它 48 个块"交流"一遍
        x = self.transformer(x)
        # -> (batch, 49, 64)

        # --- 汇总所有块的信息，做分类 ---
        # 把所有块的特征取平均，得到整张图的一个向量
        x = x.mean(dim=1)
        # -> (batch, 64)

        x = self.norm(x)
        logits = self.fc(x)
        # -> (batch, 10)
        return logits


model = TransformerMNIST().to(DEVICE)

total_params = sum(p.numel() for p in model.parameters())
print("当前运行设备：", DEVICE)
print(f"模型参数量：{total_params:,}")
print()
print("模型结构:")
print(f"  图片切成 {N_PATCHES} 个 {PATCH_SIZE}x{PATCH_SIZE} 的块")
print(f"  每个块编码成 {D_MODEL} 维向量")
print(f"  {NUM_LAYERS} 层 Transformer, 每层 {NHEAD} 个注意力头")
print()

# =========================
# 3. 损失函数和优化器
# =========================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)


# =========================
# 4. 评估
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

# 学习率调度：Transformer 的标准做法
#   前 20% 的步数逐渐升温（warmup），之后余弦平滑衰减
# 为什么需要 warmup？
#   训练初期模型参数还很乱，直接用大学习率容易"震飞"。
#   先从小学习率慢慢升温，等模型稳定了再放开。
total_steps = EPOCHS * len(train_loader)
warmup_steps = int(total_steps * 0.05)


def lr_lambda(step):
    if step < warmup_steps:
        # 线性升温: 从 0 到 1
        return (step + 1) / max(1, warmup_steps)
    # 余弦衰减: 从 1 平滑降到 0.05
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))


scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        scheduler.step()          # 每步更新学习率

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


# =========================
# 7. 看看注意力到底在看哪
# =========================
def show_attention_weights():
    """
    查看训练好的模型里，注意力到底放在了哪里

    说明：注意力权重天生会被"摊平"（49 个块平均各 1/49≈2%）。
    真正有意义的不是绝对值，而是"比平均高多少"。
    我们同时看第 1 层和最后一层，对比差异。
    """
    print("\n" + "=" * 46)
    print("注意力权重示例：模型在关注哪些块")
    print("=" * 46)

    model.eval()
    images, labels = next(iter(test_loader))
    images = images.to(DEVICE)

    label = labels[0].item()

    # 手动跑到 patch embedding 之后
    with torch.no_grad():
        blk = images[:1]
        blk = blk.unfold(2, PATCH_SIZE, PATCH_SIZE) \
                 .unfold(3, PATCH_SIZE, PATCH_SIZE)
        blk = blk.reshape(blk.size(0), -1, PATCH_DIM)
        x = model.patch_embed(blk) + model.pos_embed

        # 逐层往前跑，每层都截获注意力图
        per_layer_attn = []
        cur = x
        for layer in model.transformer.layers:
            attn_out, attn_w = layer.self_attn(
                cur, cur, cur, need_weights=True, average_attn_weights=True)
            # 完整跑一遍这一层（注意力 + 前馈 + 残差 + LayerNorm）
            cur = layer(cur)
            per_layer_attn.append(attn_w)

    AVG = 100.0 / N_PATCHES   # 均匀分布时每个块应得的百分比 ≈ 2.04%

    print(f"这张图真实标签是: {label}")
    print(f"均匀分布时每块约 {AVG:.2f}%，高于它才说明被重点关注")
    print()

    for li, aw in enumerate(per_layer_attn):
        # 取第 0 个块（左上角）对所有块的注意力
        w = aw[0, 0].reshape(7, 7) * 100

        print(f"--- 第 {li+1} 层：左上角块 看其他块的权重(%) ---")
        for r in range(7):
            line = "  "
            for c in range(7):
                v = w[r, c].item()
                # 相对于均匀值标记
                if v >= AVG * 2.0:
                    mark = "##"
                elif v >= AVG * 1.4:
                    mark = "++"
                elif v >= AVG * 1.1:
                    mark = ".."
                else:
                    mark = "  "
                line += f"{v:4.1f}{mark}"
            print(line)

        # 找出最受关注的位置
        flat = w.flatten()
        topv, topi = torch.topk(flat, 3)
        spots = []
        for v, i in zip(topv, topi):
            r, c = i.item() // 7, i.item() % 7
            spots.append(f"块({r},{c})={v.item():.1f}%")
        print(f"  最关注: {', '.join(spots)}")
        print()

    print("  ## 超过均匀值2倍   ++ 超过1.4倍   .. 超过1.1倍")
    print()
    print("  这就是 Transformer 和 CNN 的根本区别:")
    print("    CNN    : 每个像素只看固定 3x3 邻域，视野靠层层堆叠扩大")
    print("    Transformer: 每个块一步就能看到全图任意块，")
    print("                 而且'看哪里'是训练中学出来的，不是写死的")
    print()
    print("  注意到不同层的关注点不一样:")
    print("    浅层更关注局部相似块，深层更关注全局分布的块")


show_attention_weights()

print("\n" + "=" * 46)
print("对比参考")
print("=" * 46)
print("  CNN          约 99%     （卷积，图像专用，最快）")
print("  RNN          约 96%     （按行扫描，序列模型）")
print("  Transformer  约 96~97%  （这次的结果，切 49 个块）")
print()
print("为什么 Transformer 在这里没赢过 CNN？")
print("  1. 数据量不够: Transformer 需要海量数据才发威。")
print("     ViT 论文里必须先在大数据集上预训练才能超过 CNN。")
print("  2. 局部性优势: 图像相邻像素高度相关，卷积天生利用这一点。")
print("  3. 块太粗: 我们切的是 4x4 的块，切得越细效果越好但越慢。")
print()
print("Transformer 真正的杀手锏: 不依赖'局部性'假设，")
print("同一套架构能用在文本、语音、图像、蛋白质各种数据上。")
print("GPT、BERT、ViT、Stable Diffusion 全是 Transformer。")
print("=" * 46)
