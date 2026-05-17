# -*- coding: utf-8 -*-


import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np


print("=== 任务 1：环境检查 ===")
print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}\n")


print("=== 任务 2：加载数据集 ===")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))  
])


train_dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)


train_size = 50000
val_size = 10000
train_subset, val_subset = torch.utils.data.random_split(train_dataset, [train_size, val_size])


train_loader = DataLoader(train_subset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_subset, batch_size=1000, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)


def imshow(img):
    img = img / 2 + 0.5  
    npimg = img.numpy()
    plt.figure(figsize=(10, 4))
    plt.imshow(np.transpose(npimg, (1, 2, 0)), cmap='gray')
    plt.axis('off')
    plt.show()


dataiter = iter(train_loader)
images, labels = next(dataiter)
print(f"Batch shape: {images.shape} (N, C, H, W)")
print(f"Sample labels: {labels.numpy()}")


grid = torchvision.utils.make_grid(images[:8], nrow=8, padding=2)
plt.figure(figsize=(12, 3))
plt.imshow(grid.numpy().transpose((1, 2, 0)), cmap='gray')
plt.title("Sample Training Images")
plt.axis('off')
plt.show()
print("已显示 8 张样本图像。\n")


print("=== 任务 3：定义模型 ===")
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # 输入: 1x28x28
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5) 
        self.pool = nn.MaxPool2d(2, 2)               
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5) 
        self.fc1 = nn.Linear(20 * 4 * 4, 50)         
        self.fc2 = nn.Linear(50, 10)                 
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x))) 
        x = self.pool(torch.relu(self.conv2(x))) 
        x = x.view(-1, 20 * 4 * 4)               
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

model = SimpleCNN().to(device)
print(model)
print("模型定义完毕。\n")


print("=== 任务 4 & 5：开始训练... ===")

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

train_losses = []
val_losses = []
train_accs = []
val_accs = []

num_epochs = 5

for epoch in range(num_epochs):
   
    model.train()
    running_loss = 0.0
    correct_train = 0
    total_train = 0
    
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total_train += targets.size(0)
        correct_train += predicted.eq(targets).sum().item()
    
    train_loss = running_loss / len(train_loader)
    train_acc = 100. * correct_train / total_train
    train_losses.append(train_loss)
    train_accs.append(train_acc)
    
   
    model.eval()
    val_loss = 0.0
    correct_val = 0
    total_val = 0
    
    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            val_loss += loss.item()
            
            _, predicted = outputs.max(1)
            total_val += targets.size(0)
            correct_val += predicted.eq(targets).sum().item()
    
    val_loss = val_loss / len(val_loader)
    val_acc = 100. * correct_val / total_val
    val_losses.append(val_loss)
    val_accs.append(val_acc)
    
    print(f"Epoch [{epoch+1}/{num_epochs}] "
          f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
          f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%")

print("训练完成。\n")


print("=== 任务 6：测试模型 ===")
model.eval()
test_loss = 0
correct = 0
total = 0
all_preds = []
all_labels = []

with torch.no_grad():
    for inputs, targets in test_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        
        test_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(targets.cpu().numpy())

test_loss /= len(test_loader)
test_acc = 100. * correct / total
print(f"测试集 Loss: {test_loss:.4f}, 准确率: {test_acc:.2f}%")


dataiter = iter(test_loader)
images, labels = next(dataiter)
images, labels = images.to(device), labels.to(device)
outputs = model(images)
_, predicted = torch.max(outputs, 1)


img_show = images[:8].cpu()
pred_show = predicted[:8].cpu().numpy()
label_show = labels[:8].cpu().numpy()

grid = torchvision.utils.make_grid(img_show, nrow=8, padding=6)
plt.figure(figsize=(12, 3))
plt.imshow(grid.numpy().transpose((1, 2, 0)), cmap='gray')
titles = [f"真:{l}/预:{p}" for l, p in zip(label_show, pred_show)]
for i, title in enumerate(titles):
    plt.text(i*29 + 10, -10, title, fontsize=12, color='white', 
             bbox=dict(facecolor='blue', alpha=0.5))
plt.title("Test Results (True/Pred)")
plt.axis('off')
plt.show()
print("已显示测试集预测结果。\n")


print("=== 任务 7：绘制曲线 ===")
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Validation Loss')
plt.title('Loss Curve')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(train_accs, label='Train Accuracy')
plt.plot(val_accs, label='Validation Accuracy')
plt.title('Accuracy Curve')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.legend()

plt.tight_layout()
plt.show()
print("曲线绘制完毕。")


print("\n=== 任务 8：结果分析提示 (供实验报告参考) ===")
print("1. 训练 Loss 随着 Epoch 增加而下降了吗？ (观察曲线)")
print("2. 验证 Accuracy 是否逐渐提升？ (观察曲线)")
print("3. 训练和验证 Accuracy 差距大吗？ (如果差距大，可能存在过拟合，但 MNIST 通常拟合得很好)")
print("4. MNIST 比 CIFAR-10 容易得多，因为 MNIST 是黑白手写数字，结构简单；CIFAR-10 是彩色自然图像，类别多且背景复杂。")