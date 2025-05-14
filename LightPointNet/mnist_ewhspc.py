#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader
import torch.multiprocessing as mp
from torch.utils.tensorboard import SummaryWriter
from PreprocessedSPCDataset import PreprocessedSPCDataset
from tqdm import tqdm
ctx = mp.get_context('spawn')


# In[2]:


# -------------------------
# 1. 定义 U-Net + 分类头
# -------------------------
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)

class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch)
        )
    def forward(self, x):
        return self.pool_conv(x)

class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        # 反卷积上采样
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch, out_ch)
    def forward(self, x1, x2):
        x1 = self.up(x1)
        # 若尺寸不匹配则进行中心裁剪
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class UNetClassifier(nn.Module):
    def __init__(self, n_classes=10, in_channels=1024, base_ch=32, spad_channels=8):
        super().__init__()
        # 编码器
        self.inc = nn.Sequential(
            nn.Conv2d(in_channels, spad_channels, kernel_size=1),
            nn.BatchNorm2d(spad_channels),
            nn.ReLU(inplace=True),
            DoubleConv(spad_channels, base_ch)
        )
        self.down1 = Down(base_ch, base_ch*2)
        self.down2 = Down(base_ch*2, base_ch*4)
        self.down3 = Down(base_ch*4, base_ch*8)
        # 底部
        self.down4 = Down(base_ch*8, base_ch*16)
        # 解码器
        self.up1 = Up(base_ch*16, base_ch*8)
        self.up2 = Up(base_ch*8, base_ch*4)
        self.up3 = Up(base_ch*4, base_ch*2)
        self.up4 = Up(base_ch*2, base_ch)
        # 分类头：全局平均池 + 全连接
        self.global_pool = nn.AdaptiveAvgPool2d((1,1))
        self.classifier = nn.Linear(base_ch, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        # 分类
        x = self.global_pool(x)      # (B, C, 1, 1)
        x = torch.flatten(x, 1)      # (B, C)
        logits = self.classifier(x)  # (B, n_classes)
        return logits


# In[3]:


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def train_one_epoch(model, loader, criterion, optimizer, device, epoch=None, total_epochs=None):
    model.train()
    running_loss = 0.0
    correct = total = 0

    desc = f"Epoch {epoch}/{total_epochs}" if epoch and total_epochs else "Training"
    pbar = tqdm(loader, desc=desc, leave=False)
    
    for imgs, labels in pbar:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        preds = outputs.argmax(dim=1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)

        # 更新进度条后缀：平均 loss，实时 acc
        avg_loss = running_loss / total
        acc = correct / total
        pbar.set_postfix(loss=f"{avg_loss:.4f}", acc=f"{acc:.4f}")

    # 关闭进度条
    pbar.close()

    return running_loss/total, correct/total

def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(dim=1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)

    return running_loss/total, correct/total


# In[ ]:


def main():
    epochs = 100
    save_every = 10  # 每隔多少 epoch 保存一次
    best_acc   = 0.0
    model      = UNetClassifier(spad_channels=4).to(device)
    criterion  = nn.CrossEntropyLoss()
    optimizer  = optim.Adam(model.parameters(), lr=1e-3)
    writer     = SummaryWriter(log_dir='runs/unet_mnist_ewhspc')

    

    batch_size = 64

    train_ds = PreprocessedSPCDataset('./preprocessed/train')
    test_ds  = PreprocessedSPCDataset('./preprocessed/test')

    train_loader = DataLoader(train_ds,
                          batch_size=batch_size,
                          shuffle=True,
                          num_workers=8,
                          pin_memory=False,
                          multiprocessing_context=ctx)
    test_loader  = DataLoader(test_ds,
                          batch_size=batch_size,
                          shuffle=False,
                          num_workers=8,
                          pin_memory=False,
                          multiprocessing_context=ctx)

    for epoch in range(1, epochs+1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device,
                                                epoch=epoch, total_epochs=epochs)
        test_loss,  test_acc  = evaluate(model, test_loader,  criterion, device)

        # 打印
        print(f'Epoch {epoch:2d}/{epochs}  '
              f'Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f}  |  '
              f'Test Loss:  {test_loss:.4f}, Acc: {test_acc:.4f}')

        # TensorBoard 记录
        writer.add_scalar('Loss/Train', train_loss, epoch)
        writer.add_scalar('Loss/Test',  test_loss,  epoch)
        writer.add_scalar('Acc/Train',  train_acc,  epoch)
        writer.add_scalar('Acc/Test',   test_acc,   epoch)

        # 每隔 save_every 个 epoch 保存一次 checkpoint
        if epoch % save_every == 0:
            ckpt_path = f'spad_channel_4_checkpoint_epoch_{epoch}.pth'
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'train_loss': train_loss,
                'test_loss': test_loss,
                'test_acc': test_acc
            }, ckpt_path)
            print(f'>> Saved checkpoint: {ckpt_path}')

        # 保存最高 test_acc 的 checkpoint
        if test_acc > best_acc:
            best_acc = test_acc
            best_path = 'spad_channel_4_best_checkpoint.pth'
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'train_loss': train_loss,
                'test_loss': test_loss,
                'test_acc': test_acc
            }, best_path)
            print(f'>> New best model saved ({best_acc:.4f}) to {best_path}')

    # 关闭 TensorBoard writer
    writer.close()
    print('Training complete.')

if __name__ == '__main__':
    main()


# In[ ]:




