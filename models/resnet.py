import torch.nn as nn
import torchvision.models as tvm

def _adapt_cifar_stem(m):
    # 3x3 conv, stride 1, no maxpool for CIFAR
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    return m

def resnet18_cifar(num_classes: int = 10) -> nn.Module:
    model = tvm.resnet18(weights=None)
    _adapt_cifar_stem(model)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

def resnet101_cifar(num_classes: int = 10) -> nn.Module:
    model = tvm.resnet101(weights=None)
    _adapt_cifar_stem(model)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
