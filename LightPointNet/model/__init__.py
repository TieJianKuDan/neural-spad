from .UNet_spad import UNet_SPAD
from .UNet_base import UNetClassifier
from .Diff_base import DiffDepth
import torch

def get_model(model_cfg, pretrain=True):
    """根据配置返回模型实例

    Args:
        model_cfg: 模型配置字典
    """
    name = model_cfg['name']

    if name == "unet_classifier":
        model = UNetClassifier(**model_cfg['params'])
    elif name == "diffdepth":
        model = DiffDepth(**model_cfg['params'])
    else:
        raise ValueError(f"Unknown model: {name}")

    if pretrain:
        checkpoint = model_cfg['pretrained']
        state_dict = torch.load(checkpoint)['model_state']
        model.load_state_dict(state_dict, strict=False)

    return model


def get_fine_tune_model(original_model, model_cfg):
    name = model_cfg['name']
    if name == "unet_spad":
        model = UNet_SPAD(original_model, **model_cfg['params'])
    else:
        raise ValueError(f"Unknown fine tune type: {name}")
    return model


__all__ = ['get_model', 'get_fine_tune_model']