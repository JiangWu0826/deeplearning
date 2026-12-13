import os

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# =========================
# 0. 随机种子（让每次结果可复现）
# =========================
torch.manual_seed(42)

# =========================
# 1. 设置设备
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("当前运行设备：", device)

# =========================
# 2. 加载 MNIST 数据集
# =========================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# 数据已在本地时不再联网。torchvision 检查的是解压后无后缀的文件
DATA_ROOT = "./data"
_need_file = os.path.join(DATA_ROOT, "MNIST", "raw", "train-images-idx3-ubyte")
_download = not os.path.exists(_need_file)
if _download:
    print("=" * 50)
    print("本地没有 MNIST 数据，请先运行:")
    print("    python download_mnist.py --tool urllib")
    print("=" * 50)
    raise SystemExit(1)

train_dataset = torchvision.datasets.MNIST(
    root=DATA_ROOT,
    train=True,
    download=False,
    transform=transform
)

test_dataset = torchvision.datasets.MNIST(
    root=DATA_ROOT,
    train=False,
    download=False,
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)

# =========================
# 3. 构建 CNN 模型
# =========================
class CNN(nn.Module):

    def __init__(self):
        super(CNN, self).__init__()

        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)  #输入 1 通道28*28 ，输出 32 通道，3×3 卷积核 ,1次填充完整
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)  #：每池化一次尺寸减半，32*14*14

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)#64*14*14
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)#64*7*7

        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.relu3 = nn.ReLU()

        self.fc2 = nn.Linear(128, 10)  # 输出 10 个类别

    def forward(self, x):

        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)  #1个灰度通道，变成32通道，卷积核变成尺寸 

        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)

        # reshape 比 view 安全：conv/pool 输出可能内存不连续，
        # 在 GPU 上 x.view(...) 会报 "view size is not compatible with stride"
        x = x.reshape(x.size(0), -1)

        x = self.fc1(x)
        x = self.relu3(x)

        x = self.fc2(x)

        return x


model = CNN().to(device)

# =========================
# 4. 定义损失函数和优化器
# =========================
criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

# =========================
# 5. 模型训练
# =========================
epochs = 5


def evaluate(loader):
    """返回该数据集上的准确率（%），不计算梯度"""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100.0 * correct / total


for epoch in range(epochs):

    model.train()

    running_loss = 0.0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        # 清空梯度
        optimizer.zero_grad()

        # 前向传播
        outputs = model(images)

        # 计算损失
        loss = criterion(outputs, labels)

        # 反向传播
        loss.backward()

        # 更新参数
        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)

    # 每轮结束后看一次准确率，比只看 loss 直观
    acc = evaluate(test_loader)

    print(
        f"Epoch [{epoch+1}/{epochs}], "
        f"Loss: {avg_loss:.4f}, "
        f"准确率: {acc:.2f}%"
    )

# =========================
# 6. 模型测试
# =========================
accuracy = evaluate(test_loader)

print("==========================")
print(f"测试集准确率：{accuracy:.2f}%")
print("==========================")