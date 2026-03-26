import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# -------------------------- 配置 --------------------------
device = torch.device("cpu")
batch_size = 64
epochs = 10  # 为了节省时间，可以设为10轮
lr = 0.001
methods = ["Baseline", "Dropout", "BatchNorm", "WeightDecay"]
# ---------------------------------------------------------

# 数据加载
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
train_dataset = datasets.MNIST('./data', train=True, download=False, transform=transform)
test_dataset = datasets.MNIST('./data', train=False, download=False, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# 1. 基线模型 (修复版：加入了Pooling，自动计算维度)
class BaselineCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2), # 关键修改：加入池化层，尺寸减半
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)  # 再次池化
        )
        # 自动计算全连接层维度，避免手动计算错误
        with torch.no_grad():
            dummy = torch.randn(1, 1, 28, 28)
            out = self.features(dummy)
            self.fc_input_dim = out.numel()
        
        self.fc1 = nn.Linear(self.fc_input_dim, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# 2. Dropout模型
class DropoutCNN(nn.Module):
    def __init__(self, p=0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        # 同样自动计算维度
        with torch.no_grad():
            dummy = torch.randn(1, 1, 28, 28)
            out = self.features(dummy)
            self.fc_input_dim = out.numel()
            
        self.fc1 = nn.Linear(self.fc_input_dim, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)
        return x

# 3. BatchNorm模型
class BatchNormCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        # 自动计算维度
        with torch.no_grad():
            dummy = torch.randn(1, 1, 28, 28)
            out = self.features(dummy)
            self.fc_input_dim = out.numel()
            
        self.fc1 = nn.Linear(self.fc_input_dim, 128)
        self.bn_fc = nn.BatchNorm1d(128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.relu(self.bn_fc(self.fc1(x)))
        x = self.fc2(x)
        return x

# 训练函数
def train_test(model, optimizer, criterion):
    train_losses = []
    test_accs = []
    best_acc = 0
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for data, target in train_loader:
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        model.eval()
        correct = 0
        with torch.no_grad():
            for data, target in test_loader:
                output = model(data)
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
        
        avg_loss = total_loss / len(train_loader)
        acc = 100. * correct / len(test_dataset)
        train_losses.append(avg_loss)
        test_accs.append(acc)
        if acc > best_acc: best_acc = acc
        print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Acc={acc:.2f}%")
    return train_losses, test_accs, best_acc

# -------------------------- 主实验 --------------------------
criterion = nn.CrossEntropyLoss()
results = {}
final_table = []

print("开始训练 Baseline...")
model = BaselineCNN()
opt = optim.Adam(model.parameters(), lr=lr)
losses, accs, best = train_test(model, opt, criterion)
results["Baseline"] = (losses, accs)
final_table.append({"方法": "Baseline", "最高Acc": best, "最终Acc": accs[-1]})

print("\n开始训练 Dropout...")
model = DropoutCNN()
opt = optim.Adam(model.parameters(), lr=lr)
losses, accs, best = train_test(model, opt, criterion)
results["Dropout"] = (losses, accs)
final_table.append({"方法": "Dropout", "最高Acc": best, "最终Acc": accs[-1]})

print("\n开始训练 BatchNorm...")
model = BatchNormCNN()
opt = optim.Adam(model.parameters(), lr=lr)
losses, accs, best = train_test(model, opt, criterion)
results["BatchNorm"] = (losses, accs)
final_table.append({"方法": "BatchNorm", "最高Acc": best, "最终Acc": accs[-1]})

print("\n开始训练 WeightDecay...")
model = BaselineCNN() # 和Baseline结构一样
opt = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
losses, accs, best = train_test(model, opt, criterion)
results["WeightDecay"] = (losses, accs)
final_table.append({"方法": "WeightDecay", "最高Acc": best, "最终Acc": accs[-1]})

# -------------------------- 绘图与保存 --------------------------
# 1. Loss曲线
plt.figure(figsize=(10,5))
for name in methods:
    plt.plot(range(1, epochs+1), results[name][0], label=name)
plt.xlabel("Epoch")
plt.ylabel("Train Loss")
plt.title("Regularization Comparison - Train Loss")
plt.legend()
plt.savefig("正则化_Loss曲线.png", dpi=300)
print("Loss曲线图已保存。")
plt.close()

# 2. Acc曲线 (额外赠送)
plt.figure(figsize=(10,5))
for name in methods:
    plt.plot(range(1, epochs+1), results[name][1], label=name)
plt.xlabel("Epoch")
plt.ylabel("Test Accuracy (%)")
plt.title("Regularization Comparison - Test Accuracy")
plt.legend()
plt.savefig("正则化_Acc曲线.png", dpi=300)
print("Acc曲线图已保存。")
plt.close()

# 3. 表格
df = pd.DataFrame(final_table)
df.to_csv("正则化_结果表格.csv", index=False, encoding="utf-8-sig")
print("\n实验完成！所有图片和表格已保存。")
print(df)