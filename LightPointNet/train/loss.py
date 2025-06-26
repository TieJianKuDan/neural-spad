import torch.nn as nn
import torch
import math
import torch.optim as optim


def get_loss(config):
    """根据配置返回损失函数

    Args:
        config (dict): 配置字典中的'loss'部分

    Returns:
        criterion (callable): 可调用的损失函数
    """
    loss_cfg = config['loss']
    name = loss_cfg['name']
    params = loss_cfg.get('params', {})

    def mask_loss_wrapper(loss_fn):
        def wrapped(pred, target):
            valid_mask = (target > 0).detach()  # 屏蔽无效像素
            return loss_fn(pred[valid_mask], target[valid_mask])
        return wrapped

    if name == "cross_entropy":
        return nn.CrossEntropyLoss()
    elif name == "l1":
        # 深度估计 - L1损失
        return mask_loss_wrapper(nn.L1Loss(**params))
    elif name == "l2":
        return mask_loss_wrapper(nn.MSELoss(**params))
    elif name == "berhu":
        # 深度估计 - BerHu损失（L1+L2自适应）
        return mask_loss_wrapper(nn.HuberLoss(**params))

    elif name == "scale_invariant":
        # 深度估计 - 尺度不变损失
        return mask_loss_wrapper(ScaleInvariantLoss(**params))

    elif name == "gradient_loss":
        # 深度估计 - 梯度一致性损失
        return mask_loss_wrapper(GradientLoss(**params))

    else:
        raise ValueError(f"Unknown loss: {name}")


def get_optimizer(model, config):
    """返回仅优化requires_grad参数的优化器"""
    trainable_params = [
        param for param in model.parameters()
        if param.requires_grad
    ]

    optimizer_type = config['optimizer'].lower()
    lr = config['lr']

    if optimizer_type == "adam":
        return optim.Adam(trainable_params, lr=lr)
    elif optimizer_type == "sgd":
        return optim.SGD(trainable_params, lr=lr, momentum=0.9)
    elif optimizer_type == "rmsprop":
        return optim.RMSprop(trainable_params, lr=lr)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_type}")

def get_task_handler(name):
    if name == 'classification':
        return ClassificationHandler()
    elif name == 'depth':
        return DepthEstimationHandler()
    raise ValueError(f"Unknown task: {name}")

class ClassificationHandler():
    def compute_metrics(self, outputs, targets):
        preds = outputs.argmax(dim=1)
        acc = preds.eq(targets).sum().item()
        return acc


class DepthEstimationHandler():
    def compute_metrics(self, outputs, targets):
        valid_mask = (targets > 0)
        num_valid = valid_mask.sum(dim=[1, 2, 3])  # 每张图的有效像素数

        mse = ((outputs - targets) ** 2)
        mse = mse * valid_mask  # 只计算有效区域

        per_image_mse = mse.sum(dim=[1, 2, 3]) / num_valid
        per_image_rmse = torch.sqrt(per_image_mse)

        return per_image_rmse.sum().item()


def get_acc_selector(task):
    """
    根据任务名称返回一个选择函数，该函数用于比较两个指标，返回是否应该更新最优模型。

    Args:
        task (str): 任务名称，如 'depth', 'classification', 'segmentation' 等

    Returns:
        selector_fn(best_value, current_value): bool，True 表示 current 更好，更新 best
    """
    if task in ['depth']:  # 越小越好
        return (lambda best, current: current < best, float('inf'))
    elif task in ['classification', 'segmentation']:  # 越大越好
        return (lambda best, current: current > best, float('-inf'))
    else:
        raise ValueError(f"Unsupported task type: {task}")

# --------------------- 深度估计专用损失函数 ---------------------
class BerHuLoss(nn.Module):
    """自适应L1/L2混合损失，适用于深度估计"""

    def __init__(self, threshold=0.2):
        super().__init__()
        self.threshold = threshold

    def forward(self, pred, target):
        diff = torch.abs(pred - target)
        delta = self.threshold * torch.max(diff).item()

        # 当|pred-target| < delta时用L1，否则用L2
        mask = (diff < delta).float()
        loss = mask * diff + (1 - mask) * (diff ** 2 + delta ** 2) / (2 * delta)
        return loss.mean()


class ScaleInvariantLoss(nn.Module):
    """尺度不变深度损失（参考Eigen et al.）"""

    def __init__(self, lambda_=0.5):
        super().__init__()
        self.lambda_ = lambda_

    def forward(self, pred, target):
        log_diff = torch.log(pred) - torch.log(target)
        term1 = (log_diff ** 2).mean()  # 方差项
        term2 = self.lambda_ * (log_diff.mean() ** 2)  # 均值惩罚项
        return term1 - term2


class GradientLoss(nn.Module):
    """深度梯度一致性损失（平滑性约束）"""

    def __init__(self, order=1):
        super().__init__()
        self.order = order  # 1:一阶梯度, 2:二阶梯度

    def forward(self, pred, _):
        # 计算预测深度的梯度
        grad_x = torch.abs(pred[:, :, 1:, :] - pred[:, :, :-1, :])
        grad_y = torch.abs(pred[:, :, :, 1:] - pred[:, :, :, :-1])

        if self.order == 2:
            grad_x = grad_x[:, :, 1:, :] - grad_x[:, :, :-1, :]
            grad_y = grad_y[:, :, :, 1:] - grad_y[:, :, :, :-1]

        return grad_x.mean() + grad_y.mean()