#!/usr/bin/env python
# coding: utf-8

import argparse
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
from UNet import UNetClassifier
ctx = mp.get_context('spawn')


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

        avg_loss = running_loss / total
        acc = correct / total
        pbar.set_postfix(loss=f"{avg_loss:.4f}", acc=f"{acc:.4f}")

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

def parse_args():
    parser = argparse.ArgumentParser(description='Train U-Net Classifier on SPAD data')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size for training')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--spad_channels', type=int, default=8, help='Number of channels after initial operator')
    parser.add_argument('--base_ch', type=int, default=32, help='Base number of channels in U-Net')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints', help='Directory to save checkpoints')
    parser.add_argument('--data_dir', type=str, default='./preprocessed', help='Directory containing preprocessed data')
    parser.add_argument('--save_every', type=int, default=10, help='Save checkpoint every N epochs')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of workers for data loading')
    parser.add_argument('--mode', type=str, choices=['diff','conv3x3','conv1x1'],
                        default='diff', help='Mode of initial operator')
    parser.add_argument('--aggregation', type=str, choices=['max','sum'],
                        default='max', help='Aggregation method for diff mode')
    parser.add_argument('--combine', type=str, choices=['add','concat'],
                        default='add', help='Combine method for diff mode')
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Create checkpoint directory if it doesn't exist
    import os
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    model = UNetClassifier(
                        n_classes = 10,
                        in_channels=1024,
                        base_ch = args.base_ch,
                        spad_channels=args.spad_channels,
                        mode=args.mode,
                        aggregation=args.aggregation,
                        combine=args.combine).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    writer = SummaryWriter(log_dir=os.path.join(args.checkpoint_dir, 'logs'))

    train_ds = PreprocessedSPCDataset(os.path.join(args.data_dir, 'train'))
    test_ds = PreprocessedSPCDataset(os.path.join(args.data_dir, 'test'))

    train_loader = DataLoader(train_ds,
                          batch_size=args.batch_size,
                          shuffle=True,
                          num_workers=args.num_workers,
                          pin_memory=False,
                          multiprocessing_context=ctx)
    test_loader = DataLoader(test_ds,
                          batch_size=args.batch_size,
                          shuffle=False,
                          num_workers=args.num_workers,
                          pin_memory=False,
                          multiprocessing_context=ctx)

    best_acc = 0.0
    for epoch in range(1, args.epochs+1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device,
                                                epoch=epoch, total_epochs=args.epochs)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)

        print(f'Epoch {epoch:2d}/{args.epochs}  '
              f'Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f}  |  '
              f'Test Loss:  {test_loss:.4f}, Acc: {test_acc:.4f}')

        writer.add_scalar('Loss/Train', train_loss, epoch)
        writer.add_scalar('Loss/Test', test_loss, epoch)
        writer.add_scalar('Acc/Train', train_acc, epoch)
        writer.add_scalar('Acc/Test', test_acc, epoch)

        if epoch % args.save_every == 0:
            ckpt_path = os.path.join(args.checkpoint_dir, f'checkpoint_epoch_{epoch}.pth')
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'train_loss': train_loss,
                'test_loss': test_loss,
                'test_acc': test_acc,
                'args': vars(args)
            }, ckpt_path)
            print(f'>> Saved checkpoint: {ckpt_path}')

        if test_acc > best_acc:
            best_acc = test_acc
            best_path = os.path.join(args.checkpoint_dir, 'best_checkpoint.pth')
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'train_loss': train_loss,
                'test_loss': test_loss,
                'test_acc': test_acc,
                'args': vars(args)
            }, best_path)
            print(f'>> New best model saved ({best_acc:.4f}) to {best_path}')

    writer.close()
    print('Training complete.')

if __name__ == '__main__':
    main()
