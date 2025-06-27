import argparse
import torch
import os
import shutil
from datetime import datetime
import re
import sys
from utils import SpadEncoder, load_config

from model import get_model, get_fine_tune_model
from utils import get_dataloader
from train import get_loss, get_optimizer, get_task_handler, get_acc_selector, EarlyStopping
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.tensorboard import SummaryWriter
from train.train_eval import train_one_epoch, evaluate
from model.QuantDiff_base import QuantDiffDepth

device = "cuda" if torch.cuda.is_available() else "cpu"


def parse_args():
    parser = argparse.ArgumentParser(description='Train U-Net Classifier on SPAD data')
    parser.add_argument('--config', type=str, required=True, help='Path to config YAML file')
    parser.add_argument('--fine_tune', action='store_true', help='Fine tune (1) or train (0) model')
    parser.add_argument('--eval_only', action='store_true', help='Only run evaluation without training')

    parser.add_argument('--quantize', action='store_true', help='Quantize the model')
    parser.add_argument('--quant_calib_size', type=int, default=100, help='Number of samples for quantization calibration')
    parser.add_argument('--quant_output_path', type=str, default='quantized_model.pth', help='Output path for quantized model')
    parser.add_argument('--device', type=int, default=0, help='gpu divice number')
    parser.add_argument('--alpha_sig', type=float, default=0.1, help='alpha_sig number')

    return parser.parse_args()


def prepare_calibration_data(config, calib_size, spad_encoder):
    """准备量化校准数据"""
    train_loader = get_dataloader(config, train=True)
    calibration_data = []
    total_samples = 0
    
    with torch.no_grad():
        for batch in train_loader:
            data = batch[0].to(device)
            if spad_encoder is not None:
                data = spad_encoder.encode(data)
            calibration_data.append(data)
            total_samples += data.size(0)
            if total_samples >= calib_size:
                break
    
    return calibration_data


def load_model_to_quant_model(float_model, config):
    """将浮点模型加载到量化模型中"""
    base_config = config['model']['params']
    quant_model = QuantDiffDepth(
        spad_in_channels=base_config['spad_in_channels'],
        spad_out_channels=base_config['spad_out_channels'],
        base_ch=base_config['base_ch'],
        fc_mid_ch=base_config.get('fc_mid_ch', 16),
        mode=base_config['mode'],
        aggregation=base_config['aggregation'],
        combine=base_config['combine']
    ).to(device)
    
    # 将浮点权重复制到量化模型（跳过量化存根）
    float_state_dict = float_model.state_dict()
    quant_state_dict = quant_model.state_dict()
    
    # 创建映射：量化模型参数名 -> 浮点模型参数名
    param_mapping = {}
    for name in quant_state_dict.keys():
        # 跳过量化存根参数
        if 'quant' in name or 'dequant' in name:
            continue
        # 特殊处理第一层算子
        if name.startswith('inc.0.operator.'):
            # 映射格式: inc.0.operator.conv_self.weight -> inc.0.conv_self.weight
            mapped_name = name.replace('inc.0.operator.', 'inc.0.')
        else:
            mapped_name = name
        
        param_mapping[name] = mapped_name
    
    # 复制匹配的权重
    for quant_name, float_name in param_mapping.items():
        if float_name in float_state_dict:
            quant_state_dict[quant_name] = float_state_dict[float_name]
    
    quant_model.load_state_dict(quant_state_dict)
    return quant_model


def quantize_model(float_model, config, spad_encoder, calib_size=100):
    """量化模型主函数"""
    print(">> Preparing quantization...")
    
    # 1. 创建量化模型并加载浮点权重
    quant_model = load_model_to_quant_model(float_model, config)
    
    # 2. 准备校准数据
    calibration_data = prepare_calibration_data(config, calib_size, spad_encoder)
    
    # 3. 准备量化
    quant_model.prepare_quantization()
    
    # 4. 校准
    print(f">> Calibrating with {len(calibration_data)} batches...")
    quant_model.calibrate(calibration_data)
    
    # 5. 转换为量化模型
    quant_model.convert_to_quantized()
    
    print(">> Quantization complete!")
    return quant_model


def main():
    args = parse_args()
    config = load_config(args.config)

    config['spcsim']['alpha_sig'] = args.alpha_sig
    config['spcsim']['alpha_bkg'] = 1 - args.alpha_sig
    print(config)
    torch.cuda.set_device(args.device)
    
    current_time = datetime.now().strftime("%Y-%m-%d-%H_%M")
    log_dir = os.path.join(config['train']['log_dir'], current_time)

    # Create checkpoint directory if it doesn't exist
    os.makedirs(log_dir, exist_ok=True)

    config_dst = os.path.join(log_dir, 'config.yaml')
    shutil.copy2(args.config, config_dst)

    spad_encoder = SpadEncoder(config['spcsim'], device = device) if config['spcsim']['enable'] else None
    task_handler = get_task_handler(config['task'])
    test_loader = get_dataloader(config, train=False)
    criterion = get_loss(config['train'])

    # ========== 量化模式 ==========
    if args.quantize:
        print(">> Running quantization mode...")
        
        base_config = config['model']
        float_model = get_model(base_config, pretrain=False).to(device)
        
        ckpt_path = config['eval']['checkpoint']
        assert os.path.isfile(ckpt_path), f"Checkpoint {ckpt_path} not found"
        checkpoint = torch.load(ckpt_path, map_location="cuda")
        float_model.load_state_dict(checkpoint['model_state'])

        # 量化模型
        quant_model = quantize_model(
            float_model, 
            config, 
            spad_encoder,
            calib_size=args.quant_calib_size
        )
        
        # 保存量化模型
        quant_path = args.quant_output_path
        torch.save({
            'model_state': quant_model.state_dict(),
            'quantized': True
        }, quant_path)
        print(f">> Quantized model saved to {quant_path}")
        
        test_loss, test_acc = evaluate(
            quant_model, test_loader, criterion, device, task_handler, spad_encoder
        )
        print(f">> Quantized Model Eval - Loss: {test_loss:.4f}, Acc: {test_acc:.4f}")
        return
    
    if args.fine_tune:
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

    # ========== eval only ==========
    if args.eval_only:
        print(">> Running evaluation only...")
        ckpt_path = config['eval']['checkpoint']
        assert os.path.isfile(ckpt_path), f"Checkpoint {ckpt_path} not found"
        checkpoint = torch.load(ckpt_path, map_location="cuda")
        model.load_state_dict(checkpoint['model_state'])
        test_loss, test_acc = evaluate(model, test_loader, criterion, device, task_handler, spad_encoder)
        print(f'>> Eval Result - Loss: {test_loss:.4f}, Acc: {test_acc:.4f}')
        return

    # ========== training loop ==========
    optimizer = get_optimizer(model, config['train'])
    writer = SummaryWriter(log_dir=os.path.join(log_dir, 'logs'))
    train_loader = get_dataloader(config, train=True)

    epochs = config['train']['epochs']
    save_every = config['train']['save_every']
    best_model_selector, best_acc = get_acc_selector(config['task'])

    early_stopping = None
#    if 'earlystop' in config.get('train', {}):
#        earlystop_cfg = config['train']['earlystop']
#        early_stopping = EarlyStopping(
#            patience=earlystop_cfg.get('patience', 5),
#            min_delta=earlystop_cfg.get('min_delta', 1e-4)
#        )

    # scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=10)
    scheduler = ExponentialLR(optimizer, gamma = 0.985)

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, task_handler, spad_encoder,
                                                epoch=epoch, total_epochs=epochs)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device, task_handler, spad_encoder)

        scheduler.step(test_loss)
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

        if best_model_selector(best_acc, test_acc):
            best_acc = test_acc
            best_path = os.path.join(log_dir, 'best_checkpoint.pth')
            torch.save({'epoch': epoch, 'model_state': model.state_dict()}, best_path)
            print(f'>> New best model saved ({best_acc:.4f}) to {best_path}')

#        if early_stopping is not None:
#            early_stopping(test_acc)
#            if early_stopping.early_stop:
#                print(f"Early stopping at epoch {epoch}")
#                break
    writer.close()
    print('Training complete.')


if __name__ == '__main__':
    full_command = "python " + " ".join(sys.argv)
    print(full_command)
    main()
