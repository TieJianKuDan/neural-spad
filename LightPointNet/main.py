import argparse
import torch
import os
import shutil
from datetime import datetime
import re

from utils import SpadEncoder, load_config

from model import get_model, get_fine_tune_model
from utils import get_dataloader
from train import get_loss, get_optimizer, get_task_handler

from torch.utils.tensorboard import SummaryWriter
from train.train_eval import train_one_epoch, evaluate


def setup_parallel():
    # 检查CUDA是否可用
    if not torch.cuda.is_available():
        return "cpu", None

    # 获取可用的GPU数量
    num_gpus = torch.cuda.device_count()

    # 根据GPU数量设置环境变量
    if num_gpus > 1:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(num_gpus))

    return "cuda", num_gpus


# 设置设备
device, num_gpus = setup_parallel()


def parse_args():
    parser = argparse.ArgumentParser(description='Train U-Net Classifier on SPAD data')
    parser.add_argument('--config', type=str, required=True, help='Path to config YAML file')
    parser.add_argument('--fine_tune', type=int, default=0, help='Fine tune (1) or train (0) model')
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)

    current_time = datetime.now().strftime("%Y-%m-%d-%H_%M")
    log_dir = os.path.join(config['train']['log_dir'], current_time)

    # Create checkpoint directory if it doesn't exist
    os.makedirs(log_dir, exist_ok=True)

    config_dst = os.path.join(log_dir, 'config.yaml')
    shutil.copy2(args.config, config_dst)

    if args.fine_tune == 1:
        fine_tune_config = config['fine_tune']

        base_config = fine_tune_config['base']
        special_config = fine_tune_config['special']

        # 1. 动态加载原始模型
        original_model = get_model(base_config, pretrain=True)

        # 2. 动态加载微调模型
        model = get_fine_tune_model(
            original_model,
            special_config
        ).to(device)

        # 3. 根据配置冻结/解冻层
        trainable_patterns = special_config['trainable_layers']
        for name, param in model.named_parameters():
            param.requires_grad = any(
                re.match(pattern, name) for pattern in trainable_patterns
            )

        # 打印可训练参数
        print("Trainable Parameters:")
        for name, param in model.named_parameters():
            if param.requires_grad:
                print(f"\t{name}")
    else:
        base_config = config['model']
        model = get_model(base_config, pretrain=False).to(device)

    # 根据GPU数量决定是否使用DataParallel
    if num_gpus and num_gpus > 1:
        print(f"使用 {num_gpus} 个GPU进行训练")
        model = torch.nn.DataParallel(model)
        model = model.to("cuda")
    elif num_gpus == 1:
        print("使用单个GPU进行训练")
        model = model.to("cuda")
    else:
        print("使用CPU进行训练")
        model = model.to("cpu")

    criterion = get_loss(config['train'])
    optimizer = get_optimizer(model, config['train'])
    writer = SummaryWriter(log_dir=os.path.join(log_dir, 'logs'))

    spad_encoder = SpadEncoder(config['spcsim'], device) if config['spcsim']['enable'] else None

    train_loader = get_dataloader(config, train=True)
    test_loader = get_dataloader(config, train=False)

    task_handler = get_task_handler(config['task'])

    best_acc = 0.0
    epochs = config['train']['epochs']
    save_every = config['train']['save_every']

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, task_handler, spad_encoder,
                                                epoch=epoch, total_epochs=epochs)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device, task_handler, spad_encoder)

        print(f'Epoch {epoch:2d}/{epochs}  '
              f'Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f}  |  '
              f'Test Loss:  {test_loss:.4f}, Acc: {test_acc:.4f}')

        writer.add_scalar('Loss/Train', train_loss, epoch)
        writer.add_scalar('Loss/Test', test_loss, epoch)
        writer.add_scalar('Acc/Train', train_acc, epoch)
        writer.add_scalar('Acc/Test', test_acc, epoch)

        if epoch % save_every == 0:
            ckpt_path = os.path.join(log_dir, f'checkpoint_epoch_{epoch}.pth')
            torch.save({'epoch': epoch, 'model_state': model.state_dict()}, ckpt_path)
            print(f'>> Saved checkpoint: {ckpt_path}')

        if test_acc > best_acc:
            best_acc = test_acc
            best_path = os.path.join(log_dir, 'best_checkpoint.pth')
            torch.save({'epoch': epoch, 'model_state': model.state_dict()}, best_path)
            print(f'>> New best model saved ({best_acc:.4f}) to {best_path}')

    writer.close()
    print('Training complete.')


if __name__ == '__main__':
    main()
