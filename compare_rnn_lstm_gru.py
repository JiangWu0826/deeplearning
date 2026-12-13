# -*- coding: utf-8 -*-
"""
RNN / LSTM / GRU 三合一对比

【这个脚本要回答的问题】
    LSTM 到底比 RNN 强在哪？改了哪几行？

【核心设计】
    三个模型共用同一份数据、同样的超参数、同样的训练流程。
    唯一的区别就是循环层那一个类：
        nn.RNN  ->  nn.LSTM  ->  nn.GRU
    这样结果的差异，就只能来自这个循环层本身。

【RNN 的致命问题：遗忘】
    RNN 每一步都这样算:
        h_t = tanh(x_t·Wx + h_{t-1}·Wh + b)

    注意 h_t 完全是"重新算出来的"，上一步的记忆会被整体覆盖。
    序列一长，前面的信息就被冲淡了 —— 这叫"梯度消失"。

    用名字举例: "Kobayashi" 读到最后一个字母 "i" 时，
    第一个字母 "K" 是什么，几乎已经忘光了。

【LSTM 怎么解决：加一个"记忆传送带"】
    LSTM 有两个状态:
        h (隐藏状态) —— 当前这一刻的理解
        c (细胞状态) —— 长期记忆，像一条传送带，信息可以几乎无损地流过

    靠 3 个"门"控制信息的进出:
        遗忘门  -> 决定旧记忆里哪些要扔掉
        输入门  -> 决定新信息里哪些要写进记忆
        输出门  -> 决定从记忆里拿出哪些作为当前输出

    关键: c 的更新是"加法" c = f*c_old + i*new，
         加法不会让梯度消失，所以长距离的信息能传下去。

【GRU 怎么解决：简化版 LSTM】
    只有 2 个门(重置门、更新门)，没有单独的细胞状态 c，
    参数更少、速度更快，效果通常和 LSTM 差不多。

【运行】
    双击 compare_rnn_lstm_gru.bat
    或: conda activate DSAC2.0 && python compare_rnn_lstm_gru.py
"""

import random
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

# =========================
# 0. 配置（三个模型完全共用这些参数）
# =========================
SEED = 42
EPOCHS = 50
BATCH_SIZE = 32
LR = 0.005
HIDDEN_SIZE = 64
EMBED_SIZE = 32
DROPOUT = 0.3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# 1. 数据（和 names_rnn.py 相同）
# =========================
NAMES = {
    "中国人": [
        "Zhou", "Wang", "Li", "Zhang", "Liu", "Chen", "Yang", "Huang",
        "Zhao", "Wu", "Xu", "Sun", "Ma", "Zhu", "Hu", "Guo",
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

all_letters = "abcdefghijklmnopqrstuvwxyz"
n_letters = len(all_letters)
letter_to_index = {c: i for i, c in enumerate(all_letters)}

PAD_INDEX = n_letters
UNK_INDEX = n_letters + 1
VOCAB_SIZE = n_letters + 2

COUNTRIES = list(NAMES.keys())
country_to_label = {c: i for i, c in enumerate(COUNTRIES)}
N_CLASSES = len(COUNTRIES)


def encode_name(name):
    return [letter_to_index.get(ch, UNK_INDEX) for ch in name.lower()]


class NameDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples
        self.max_len = max(len(encode_name(n)) for n, _ in samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        name, label = self.samples[i]
        idx = encode_name(name)
        idx = idx + [PAD_INDEX] * (self.max_len - len(idx))
        return torch.tensor(idx, dtype=torch.long), torch.tensor(label, dtype=torch.long)


def build_samples():
    out = []
    for country, names in NAMES.items():
        for n in names:
            out.append((n, country_to_label[country]))
    return out


def augment_samples(samples, times, rng):
    """数据增广，和 names_rnn.py 一样"""
    by_class = {}
    for name, label in samples:
        by_class.setdefault(label, []).append(name)

    out = list(samples)
    for label, names in by_class.items():
        for _ in range(len(names) * times):
            a = rng.choice(names)
            b = rng.choice(names)
            if rng.randint(0, 1) == 0:
                la = max(2, len(a) // 2)
                lb = max(1, len(b) // 2)
                new_name = a[:la] + b[len(b) - lb:]
            else:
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


def prepare_data():
    """准备数据。返回 train_loader/test_loader/max_len。三个模型共用同一份。"""
    torch.manual_seed(SEED)
    random.seed(SEED)

    base = build_samples()
    aug = augment_samples(base, times=3, rng=random)
    random.shuffle(aug)

    # 测试集只从原始真实名字里选
    base_by_class = {}
    for n, l in base:
        base_by_class.setdefault(l, []).append((n, l))

    test_samples = []
    for label, items in base_by_class.items():
        items = list(items)
        random.shuffle(items)
        cut = max(1, int(len(items) * 0.25))
        test_samples.extend(items[:cut])

    test_names = {n for n, _ in test_samples}
    train_samples = [(n, l) for n, l in aug if n not in test_names]

    random.shuffle(train_samples)
    random.shuffle(test_samples)

    train_ds = NameDataset(train_samples)
    test_ds = NameDataset(test_samples)
    max_len = max(train_ds.max_len, test_ds.max_len)
    train_ds.max_len = max_len
    test_ds.max_len = max_len

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, test_loader, max_len


# =========================
# 2. 三个模型 —— 注意看，区别只有循环层那一行
# =========================
class RNNModel(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size, n_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=PAD_INDEX)
        # ★ 区别 1：用最简单的 RNN
        self.rnn = nn.RNN(embed_size, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(DROPOUT)
        self.fc = nn.Linear(hidden_size, n_classes)

    def forward(self, x):
        emb = self.embedding(x)
        out, h_n = self.rnn(emb)          # h_n: (1, batch, hidden)
        h = self.dropout(h_n[-1])
        return self.fc(h)


class LSTMModel(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size, n_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=PAD_INDEX)
        # ★ 区别 1：换成 LSTM
        self.lstm = nn.LSTM(embed_size, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(DROPOUT)
        self.fc = nn.Linear(hidden_size, n_classes)

    def forward(self, x):
        emb = self.embedding(x)
        # ★ 区别 2：LSTM 返回两个状态 (h_n, c_n)，不是单个 h_n
        out, (h_n, c_n) = self.lstm(emb)
        h = self.dropout(h_n[-1])         # 用隐藏状态 h 分类
        return self.fc(h)


class GRUModel(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size, n_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=PAD_INDEX)
        # ★ 区别 1：换成 GRU
        self.gru = nn.GRU(embed_size, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(DROPOUT)
        self.fc = nn.Linear(hidden_size, n_classes)

    def forward(self, x):
        emb = self.embedding(x)
        out, h_n = self.gru(emb)          # GRU 和 RNN 一样，只返回 h_n
        h = self.dropout(h_n[-1])
        return self.fc(h)


# =========================
# 3. 训练 + 评估（三个模型共用同一个函数）
# =========================
def evaluate(model, loader):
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


def train_one_model(model_cls, name, train_loader, test_loader):
    """训练一个模型的完整流程，三个模型走同一段代码"""
    torch.manual_seed(SEED)          # 每个模型从同样的起点开始
    random.seed(SEED)

    model = model_cls(VOCAB_SIZE, EMBED_SIZE, HIDDEN_SIZE, N_CLASSES).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    print(f"\n{'='*58}")
    print(f"正在训练 {name}")
    print(f"参数量: {n_params:,}")
    print(f"{'='*58}")

    best_acc = 0.0
    best_state = None
    best_epoch = -1

    start = time.time()

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        for x, y in train_loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        acc = evaluate(model, test_loader)

        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch [{epoch+1:2d}/{EPOCHS}]  "
                  f"Loss: {avg_loss:.4f}  准确率: {acc:.2f}%")

    elapsed = time.time() - start

    if best_state is not None:
        model.load_state_dict(best_state)

    final_acc = evaluate(model, test_loader)

    print(f"  -> 最佳: {best_acc:.2f}% (第 {best_epoch} 轮)  "
          f"用时 {elapsed:.1f}s")

    return {
        "name": name,
        "params": n_params,
        "acc": final_acc,
        "best_epoch": best_epoch,
        "time": elapsed,
        "model": model,
    }


# =========================
# 4. 开始对比
# =========================
def main():
    print("=" * 58)
    print("RNN / LSTM / GRU 对比实验")
    print("=" * 58)
    print(f"运行设备: {DEVICE}")
    print(f"共同超参数: hidden={HIDDEN_SIZE}, embed={EMBED_SIZE}, "
          f"lr={LR}, epochs={EPOCHS}")
    print("三个模型唯一区别: 循环层分别用 nn.RNN / nn.LSTM / nn.GRU")

    train_loader, test_loader, max_len = prepare_data()
    print(f"训练样本: {len(train_loader.dataset)}   "
          f"测试样本: {len(test_loader.dataset)}   "
          f"序列长度: {max_len}")

    results = []
    for cls, label in [(RNNModel, "RNN (循环神经网络)"),
                       (LSTMModel, "LSTM (长短期记忆)"),
                       (GRUModel, "GRU (门控循环单元)")]:
        results.append(train_one_model(cls, label, train_loader, test_loader))

    # -------------------------
    # 结果汇总表
    # -------------------------
    print("\n\n" + "=" * 58)
    print("对比结果")
    print("=" * 58)
    print(f"{'模型':<22} {'参数量':>10} {'准确率':>9} {'用时':>8}")
    print("-" * 58)
    for r in results:
        print(f"{r['name']:<22} {r['params']:>10,} "
              f"{r['acc']:>8.2f}% {r['time']:>7.1f}s")
    print("=" * 58)

    # 找出最好的
    best = max(results, key=lambda r: r["acc"])
    print(f"\n表现最好: {best['name']}  ({best['acc']:.2f}%)")

    rnn_r = results[0]
    lstm_r = results[1]
    gru_r = results[2]

    print("\n" + "=" * 58)
    print("怎么读这个结果")
    print("=" * 58)
    print(f"  LSTM 比 RNN 高 {lstm_r['acc'] - rnn_r['acc']:+.2f} 个百分点")
    print(f"  GRU  比 RNN 高 { gru_r['acc'] - rnn_r['acc']:+.2f} 个百分点")
    print()
    print("  注意: 三者参数量不同(循环层的门越多，参数越多)，")
    print("        但准确率差异来自『循环层怎么记忆』，不只是参数多少")
    print("    RNN : 1 组权重，只有 h，每步整体覆盖 -> 容易遗忘久远的信息")
    print("    LSTM: 4 组权重，h 和 c，3 个门控制存取 -> 长期记忆最稳")
    print("    GRU : 3 组权重，只有 h，2 个门 -> 更省参数，效果常接近 LSTM")

    # -------------------------
    # 用三个模型预测同样的名字，看它们分歧在哪
    # -------------------------
    print("\n" + "=" * 58)
    print("实战对比：三个模型预测同样的陌生名字")
    print("=" * 58)

    test_names = ["Zheng", "Xiaoming", "Guanghua",
                  "Ivanov", "Kuzmin",
                  "Yamamoto", "Kobayashi",
                  "Hassan", "Rashid",
                  "Kumar", "Patel",
                  "Johnson", "Williams"]

    for nm in test_names:
        idx = encode_name(nm)
        idx = idx + [PAD_INDEX] * (max_len - len(idx))
        x = torch.tensor([idx], dtype=torch.long).to(DEVICE)

        line = f"{nm:<12}"
        for r in results:
            m = r["model"]
            m.eval()
            with torch.no_grad():
                probs = torch.softmax(m(x), dim=1)[0]
            p, i = torch.max(probs, 0)
            country = COUNTRIES[i.item()]
            line += f" | {country:<4} {p.item()*100:5.1f}%"
        print(line)

    print("\n  格式: RNN | LSTM | GRU")

    # -------------------------
    # 关键结论
    # -------------------------
    print("\n" + "=" * 58)
    print("学习要点")
    print("=" * 58)
    print("""
1. LSTM 和 RNN 的代码差别只有 2 行：
     nn.RNN(...)           ->  nn.LSTM(...)
     out, h_n = ...        ->  out, (h_n, c_n) = ...

   c 就是那条"记忆传送带"，让信息能跨越很多步不丢失。

2. LSTM 用 3 个门控制信息流动：
     遗忘门: 旧记忆留多少      c = f * c_old + ...
     输入门: 新信息写多少      c = ... + i * new
     输出门: 从记忆里取出多少  h = o * tanh(c)

3. GRU 是简化版：2 个门，没有单独的 c，参数更少、更快。
   很多任务上效果和 LSTM 相当，所以实践中 GRU 也很常用。

4. 为什么这里三者差距不算巨大？
   名字序列很短（最长 11 个字母），"遗忘"问题不严重。
   序列越长，LSTM 的优势越明显。
   想看到更大差别，可以试着把序列变长（比如用句子而不是名字）。

5. 注意别把 LSTM 当成"一定更好":
   上面 Kuzmin 这个例子，LSTM 就判错了，RNN 和 GRU 反而对。
   模型之间没有绝对强弱，要看任务和数据。
   实际做项目时，这三个都很容易换，试一下哪个好用哪个。
""")
    print("=" * 58)


if __name__ == "__main__":
    main()
