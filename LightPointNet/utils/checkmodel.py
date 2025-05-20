import torch

if __name__ == '__main__':
    # model_pth = "/home/hanmeng/Documents/neural-spad/LightPointNet/checkpoints/UNet_ORIGINAL/2025-05-20-11_29/checkpoint_epoch_10.pth"
    model_pth = "/home/hanmeng/Documents/neural-spad/LightPointNet/checkpoints/UNetClassifier_MNIST/checkpoint_epoch_50.pth"

    net = torch.load(model_pth, map_location=torch.device('cpu'))
    for key, value in net['model_state'].items():
        print(key, value.size(), sep=" ")