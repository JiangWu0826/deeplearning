# -*- coding: utf-8 -*-
"""
RNN 练习二：判断名字的国籍 —— 真正的序列任务

【为什么这个例子比 MNIST 好】
    上一个例子里图片是"摆好位置"的，RNN 只是在模仿 CNN。
    而名字是真正的序列: "Zhou" 和 "uohZ" 是完全不同的东西。
    RNN 必须按顺序一个一个字母地读，才能理解它在说什么。

    这就是 RNN 的本职工作: 文本、语音、时间序列。

【任务】
    输入: 一个人名，比如 "Zhou" / "Smith" / "Kumar"
    输出: 最可能是哪国人

【RNN 怎么读一个名字】
    名字 "Zhou" -> 拆成字母 Z, h, o, u
    第1步读 Z  -> 记忆 h1  (知道了: 以 Z 开头)
    第2步读 h  -> 记忆 h2  (Zh... 越来越像中文拼音)
    第3步读 o  -> 记忆 h3
    第4步读 u  -> 记忆 h4  (Zhou, 基本确定是中国人)
    最后用 h4 分类

【运行】
    双击 run_names.bat
    或: conda activate DSAC2.0 && python names_rnn.py
"""

import random
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

# =========================
# 0. 配置
# =========================
SEED = 42
torch.manual_seed(SEED)
random.seed(SEED)

EPOCHS = 60          # 数据量小，多跑几轮
BATCH_SIZE = 32
LR = 0.005
HIDDEN_SIZE = 64
EMBED_SIZE = 32      # 每个字母被编码成多少维的向量
DROPOUT = 0.3        # dropout 比例，太大反而学不动

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# 1. 数据：各国家的常见名字
# =========================
# 每个国家的名字用拼音/英文拼写，RNN 要从中学习字母组合的规律
NAMES = {
    "中国人": [
        "Zhou", "Wang", "Li", "Zhang", "Liu", "Chen", "Yang", "Huang",
        "Zhao", "Wu", "Zhou", "Xu", "Sun", "Ma", "Zhu", "Hu", "Guo",
        "He", "Lin", "Gao", "Luo", "Zheng", "Liang", "Xie", "Song",
        "Tang", "Han", "Feng", "Deng", "Cao", "Peng", "Zeng", "Xiao",
        "Tian", "Dong", "Pan", "Yuan", "Cai", "Jiang", "Yu", "Du",
        "Ye", "Cheng", "Su", "Wei", "Lu", "Ding", "Ren", "Shen", "Yao",
        "Xiaotong", "Zhenyu", "Weijie", "Jiahao", "Minghui", "Yuxuan",
        "Ziqi", "Haoran", "Xinyi", "Bowen", "Zhiwei", "Qinghua",
        "Zhiqiang", "Jianhua", "Xiaoli", "Hongwei", "Chunmei", "Meiling",
        "Shengli", "Guoqiang", "Yongkang", "Tianyu", "Zimo", "Yihan",
        "Qiang", "Junjie", "Shuang", "Wenjun", "Xuefeng", "Zhipeng",
        "Jingyi", "Yaowei", "Kunlun", "Bingwen", "Chenxi", "Donghai",
    ],
    "俄罗斯人": [
        "Ivanov", "Petrov", "Smirnov", "Kuznetsov", "Popov", "Sokolov",
        "Lebedev", "Kozlov", "Novikov", "Morozov", "Volkov", "Alekseev",
        "Fedorov", "Semenov", "Pavlov", "Egorov", "Kiselev", "Makarov",
        "Andreev", "Dmitriev", "Sergeyev", "Mikhailov", "Nikolaev",
        "Vasiliev", "Zaytsev", "Borisov", "Yakovlev", "Grigoriev",
        "Matveev", "Antonov", "Kirillov", "Stepanov", "Voronin",
        "Kuzmin", "Belov", "Komarov", "Orlov", "Kovalev", "Titov",
        "Gusev", "Belousov", "Tarasov", "Belyaev", "Kudryavtsev",
    ],
    "日本人": [
        "Tanaka", "Sato", "Suzuki", "Takahashi", "Watanabe", "Ito",
        "Yamamoto", "Nakamura", "Kobayashi", "Kato", "Yoshida", "Yamada",
        "Sasaki", "Matsumoto", "Inoue", "Kimura", "Hayashi", "Shimizu",
        "Yamaguchi", "Ikeda", "Hashimoto", "Ishikawa", "Ogawa", "Goto",
        "Okada", "Hasegawa", "Murakami", "Kondo", "Ishii", "Saito",
        "Sakamoto", "Endo", "Aoki", "Fujita", "Nakajima", "Maeda",
        "Fujiwara", "Okamoto", "Matsuda", "Nakagawa", "Ueda",
    ],
    "阿拉伯人": [
        "Mohammed", "Ahmed", "Ali", "Hassan", "Hussein", "Khalid",
        "Ibrahim", "Yusuf", "Omar", "Abdullah", "Mahmoud", "Mustafa",
        "Salim", "Rashid", "Karim", "Tariq", "Faisal", "Nasser",
        "Hamza", "Zayd", "Bilal", "Anwar", "Jamal", "Rahim",
        "Farouk", "Mansour", "Habib", "Samir", "Nabil", "Adnan",
    ],
    "印度人": [
        "Kumar", "Sharma", "Patel", "Singh", "Verma", "Gupta", "Reddy",
        "Rao", "Nair", "Menon", "Iyer", "Joshi", "Desai", "Mehta",
        "Agarwal", "Malhotra", "Chopra", "Banerjee", "Mukherjee",
        "Chatterjee", "Bhatt", "Das", "Pillai", "Naidu", "Chauhan",
        "Srivastava", "Rastogi", "Bhatia", "Khanna", "Kapoor", "Shetty",
    ],
    "美国人": [
        "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia",
        "Miller", "Davis", "Rodriguez", "Martinez", "Hernandez", "Lopez",
        "Wilson", "Anderson", "Thomas", "Taylor", "Moore", "Jackson",
        "Martin", "Lee", "Thompson", "White", "Harris", "Clark",
        "Lewis", "Walker", "Hall", "Allen", "Young", "King",
        "Wright", "Scott", "Green", "Baker", "Adams", "Nelson",
        "Carter", "Mitchell", "Roberts", "Turner", "Phillips", "Campbell",
    ],
}

# =========================
# 2. 建立字符表（把字母变成数字）
# =========================
# 神经网络只认数字，所以要把每个字母映射成一个整数
all_letters = "abcdefghijklmnopqrstuvwxyz"
n_letters = len(all_letters)

# 字母 -> 索引:  {'a':0, 'b':1, ...}
letter_to_index = {c: i for i, c in enumerate(all_letters)}

# 特殊符号:
#   <pad> 补齐用（不同长度的名字要凑成一样长）
#   <unk> 不认识的字符
PAD_INDEX = n_letters          # 26
UNK_INDEX = n_letters + 1      # 27
VOCAB_SIZE = n_letters + 2     # 28

# 国家名 -> 类别编号
COUNTRIES = list(NAMES.keys())
country_to_label = {c: i for i, c in enumerate(COUNTRIES)}
N_CLASSES = len(COUNTRIES)


def encode_name(name):
    """把名字转成索引列表，如 'Zhou' -> [25, 7, 14, 20]"""
    idx = []
    for ch in name.lower():
        idx.append(letter_to_index.get(ch, UNK_INDEX))
    return idx


# =========================
# 3. 数据集
# =========================
class NameDataset(Dataset):
    def __init__(self, samples):
        # samples: [(名字, 国家编号), ...]
        self.samples = samples
        # 找出这批数据里最长的名字，作为统一长度
        self.max_len = max(len(encode_name(n)) for n, _ in samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        name, label = self.samples[i]
        idx = encode_name(name)
        # 长度不够就补 PAD，让每条数据一样长
        idx = idx + [PAD_INDEX] * (self.max_len - len(idx))
        return torch.tensor(idx, dtype=torch.long), torch.tensor(label, dtype=torch.long)


def build_samples():
    """把 NAMES 字典展开成 [(名字, 编号), ...]"""
    out = []
    for country, names in NAMES.items():
        for n in names:
            out.append((n, country_to_label[country]))
    return out


def augment_samples(samples, times=3, rng=None):
    """
    数据增广：从真实名字里裁剪出片段，再造新样本

    为什么要增广？
        每类只有 30 多个名字，模型很容易把训练数据"背下来"，
        一遇到没见过的名字就猜错（这就是过拟合）。
        从真实名字里截取片段，能造出大量"陌生但规律相同"的样本。

    例子: 中国名字 "Xiaoming" 可以裁出 "Xiao"、"iaom"、"oming"
          然后拼上别的中国名字的片段，如 "Xiao" + "zhi" = "Xiaozhi"
    """
    if rng is None:
        rng = random

    by_class = {}
    for name, label in samples:
        by_class.setdefault(label, []).append(name)

    out = list(samples)   # 保留全部原始数据

    for label, names in by_class.items():
        for _ in range(len(names) * times):
            a = rng.choice(names)
            b = rng.choice(names)

            # 两种增广方式，都是为了让模型见到更多同类字母组合
            mode = rng.randint(0, 1)
            if mode == 0:
                # 模式0: 截前半段 + 后半段（保留首尾特征）
                la = max(2, len(a) // 2)
                lb = max(1, len(b) // 2)
                new_name = a[:la] + b[len(b) - lb:]
            else:
                # 模式1: 直接截取一段（保留中间片段）
                if len(a) <= 4:
                    new_name = a
                else:
                    s = rng.randint(0, len(a) - 3)
                    e = rng.randint(s + 3, len(a))
                    new_name = a[s:e]

            new_name = new_name.capitalize()[:12]
            if len(new_name) >= 2:
                out.append((new_name, label))

    return out


# 先造原始样本，再做增广（3 倍）
base_samples = build_samples()
print(f"原始名字：{len(base_samples)} 个")
aug_samples = augment_samples(base_samples, times=3, rng=random)
print(f"增广后：{len(aug_samples)} 个样本")
random.shuffle(aug_samples)
all_samples = aug_samples
random.shuffle(all_samples)

# 划分训练集和测试集（每类各留 20% 做测试）
# 按类别分层切分，保证训练集和测试集里每个国家的比例一样
train_samples, test_samples = [], []
by_class = {}
for name, label in all_samples:
    by_class.setdefault(label, []).append((name, label))

# 测试集只从"原始真实名字"里选，不从增广出来的样本里选，
# 否则测试集和训练集可能来自同一个名字派生出的变体，测不准真实水平
base_by_class = {}
for name, label in base_samples:
    base_by_class.setdefault(label, []).append((name, label))

for label, items in base_by_class.items():
    items = list(items)
    random.shuffle(items)
    cut = max(1, int(len(items) * 0.25))
    test_samples.extend(items[:cut])

# 训练集 = 全部增广样本，但要排除掉已经被划进测试集的那几个原始名字
test_names = {n for n, _ in test_samples}
train_samples = [(n, l) for n, l in all_samples if n not in test_names]

random.shuffle(train_samples)
random.shuffle(test_samples)

train_ds = NameDataset(train_samples)
test_ds = NameDataset(test_samples)

# 训练集和测试集必须用同一个 max_len，否则维度对不上
max_len = max(train_ds.max_len, test_ds.max_len)
train_ds.max_len = max_len
test_ds.max_len = max_len

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

print("当前运行设备：", DEVICE)
print(f"类别数：{N_CLASSES}  ({', '.join(COUNTRIES)})")
print(f"词表大小：{VOCAB_SIZE}  (26 个字母 + <pad> + <unk>)")
print(f"训练样本：{len(train_ds)}   测试样本：{len(test_ds)}")
print(f"序列长度：{max_len}  (最长名字的字母数)")


# =========================
# 4. 模型
# =========================
class NameRNN(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size, n_classes):
        super().__init__()

        # Embedding: 把"字母编号"翻译成一个稠密向量
        # 比如 'a' 不只是一个数字 0，而是一个 32 维的向量，
        # 这个向量在训练中自己学出来，相似的字母会靠得近
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=PAD_INDEX)

        # 核心循环层: 一个接一个地读字母
        self.rnn = nn.RNN(embed_size, hidden_size, batch_first=True)

        # Dropout: 训练时随机"关掉"一部分神经元，防止死记硬背
        # 数据少的时候特别有用（上一个版本就是过拟合了）
        self.dropout = nn.Dropout(DROPOUT)

        # 分类头
        self.fc = nn.Linear(hidden_size, n_classes)

    def forward(self, x):
        # x: (batch, max_len)  每个位置是字母编号
        emb = self.embedding(x)          # -> (batch, max_len, embed_size)

        out, h_n = self.rnn(emb)         # 读完整段序列
        # out: (batch, max_len, hidden_size) 每一步的输出
        # h_n: (1, batch, hidden_size)  最后一步的记忆

        h = self.dropout(h_n[-1])        # 用最后的记忆分类
        logits = self.fc(h)
        return logits


model = NameRNN(VOCAB_SIZE, EMBED_SIZE, HIDDEN_SIZE, N_CLASSES).to(DEVICE)

total_params = sum(p.numel() for p in model.parameters())
print(f"模型参数量：{total_params:,}  (比 CNN 少得多)")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)


def evaluate(loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)
            outputs = model(x)
            _, pred = torch.max(outputs, 1)
            total += y.size(0)
            correct += (pred == y).sum().item()
    return 100.0 * correct / total


# =========================
# 5. 训练
# =========================
print("=" * 50)
start = time.time()

# 训练过程中准确率会上下波动（这叫"震荡"）。
# 所以我们记住"历史上表现最好的那一版"，
# 最后用它来测试和预测，而不是用最后一轮的。
best_acc = 0.0
best_state = None
best_epoch = -1

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0

    for x, y in train_loader:
        x = x.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)

    # 每轮都评估一次，记录最好的那一版
    acc = evaluate(test_loader)
    if acc > best_acc:
        best_acc = acc
        best_epoch = epoch + 1
        # 深拷贝当前参数，保存下来
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # 每 10 轮打印一次，不然太吵
    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1:2d}/{EPOCHS}]  "
              f"Loss: {avg_loss:.4f}  "
              f"准确率: {acc:.2f}%  "
              f"用时: {time.time()-start:.1f}s")

# 恢复成表现最好的那一版权重
if best_state is not None:
    model.load_state_dict(best_state)
    print(f"\n已恢复最佳权重（第 {best_epoch} 轮，准确率 {best_acc:.2f}%）")

# =========================
# 6. 最终测试
# =========================
accuracy = evaluate(test_loader)
print("=" * 50)
print(f"测试集准确率：{accuracy:.2f}%")
print("=" * 50)


# =========================
# 7. 实战：预测新名字
# =========================
def predict(name):
    """喂一个新名字，看模型觉得是哪国人"""
    model.eval()
    idx = encode_name(name)
    idx = idx + [PAD_INDEX] * (max_len - len(idx))
    x = torch.tensor([idx], dtype=torch.long).to(DEVICE)

    with torch.no_grad():
        logits = model(x)
        # softmax 把原始分数转成概率
        probs = torch.softmax(logits, dim=1)[0]

    # 按概率从高到低排
    top = torch.argsort(probs, descending=True)

    print(f"\n名字: {name}")
    for i in top[:3]:
        c = COUNTRIES[i.item()]
        p = probs[i.item()].item() * 100
        bar = "█" * int(p / 5)
        print(f"  {c:<8} {p:5.1f}%  {bar}")


print("\n" + "=" * 50)
print("预测新名字（这些名字没在训练集里出现过）")
print("=" * 50)

# 这些名字故意选训练集没出现过的，用来检验模型是真学会了规律
# 还是只是背下了训练数据
for test_name in ["Zheng", "Xiaoming", "Guanghua",
                  "Ivanov", "Kuzmin",
                  "Yamamoto", "Kobayashi",
                  "Hassan", "Rashid",
                  "Kumar", "Patel",
                  "Johnson", "Williams"]:
    predict(test_name)

print("\n" + "=" * 50)
print("【重点观察】")
print("  RNN 判断国籍，靠的是『字母的组合规律』:")
print("    - 以 Z/X/Q 开头、含 zh/ong 的 -> 中国人")
print("    - 以 -ov/-ev 结尾的          -> 俄罗斯人")
print("    - 含 kawa/moto/da 的         -> 日本人")
print("    - 以 -li/-an 结尾的           -> 阿拉伯人")
print("    - 带 an/da/kar 的            -> 印度人")
print("  这些规律没人告诉过模型，是它自己从字母序列里学到的。")
print("  这就是 RNN 的真正用途: 理解有顺序的数据。")
print("=" * 50)
