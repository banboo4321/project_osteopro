import torch
from torch import nn


def norm(channels):
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class Residual3D(nn.Module):
    def __init__(self, incoming, outgoing, stride=1):
        super().__init__()
        self.main = nn.Sequential(nn.Conv3d(incoming, outgoing, 3, stride=stride, padding=1, bias=False),
                                  norm(outgoing), nn.ReLU(inplace=True),
                                  nn.Conv3d(outgoing, outgoing, 3, padding=1, bias=False), norm(outgoing))
        self.shortcut = nn.Identity() if incoming == outgoing and stride == 1 else nn.Sequential(
            nn.Conv3d(incoming, outgoing, 1, stride=stride, bias=False), norm(outgoing))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, image):
        return self.relu(self.main(image) + self.shortcut(image))


class ThreeVertebraClassifier(nn.Module):
    """Shared 3D encoder; concatenate features in the fixed T10/T11/T12 order."""
    def __init__(self, base_channels=16, dropout=.35, num_classes=3):
        super().__init__()
        width = base_channels
        self.encoder = nn.Sequential(
            nn.Conv3d(1, width, 3, stride=2, padding=1, bias=False), norm(width), nn.ReLU(inplace=True),
            Residual3D(width, width), Residual3D(width, width * 2, 2),
            Residual3D(width * 2, width * 4, 2), Residual3D(width * 4, width * 8, 2),
            nn.AdaptiveAvgPool3d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(3 * width * 8, width * 8),
                                  nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(width * 8, num_classes))

    def forward(self, images):
        if images.ndim != 6 or images.shape[1:3] != (3, 1):
            raise ValueError('Expected B x 3 vertebrae x 1 channel x D x H x W.')
        batch = images.shape[0]
        encoded = self.encoder(images.flatten(0, 1)).reshape(batch, -1)
        return self.head(encoded)


def build_model(config):
    if config['model']['name'] != 'shared_resnet3d_gn':
        raise ValueError('Unknown model architecture.')
    return ThreeVertebraClassifier(base_channels=config['model']['base_channels'],
                                   dropout=config['model']['dropout'], num_classes=len(config['classes']))
