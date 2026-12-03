"""Pune semantic-segmentation model definitions for isolated experiments."""
from __future__ import annotations

from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_large, mobilenet_v3_small

try:
    from .footpath_multitask import ConvNormAct, UpBlock
except ImportError:  # Support direct execution of the experiment script.
    from footpath_multitask import ConvNormAct, UpBlock


class MobileNetV3SmallUNet(nn.Module):
    """Existing MobileNetV3-Small U-Net segmentation architecture, standalone."""

    def __init__(self) -> None:
        super().__init__()
        self.features = mobilenet_v3_small(weights=None).features
        self.up32 = UpBlock(576, 48, 128)
        self.up64 = UpBlock(128, 24, 96)
        self.up128 = UpBlock(96, 16, 64)
        self.up256 = UpBlock(64, 16, 48)
        self.final_up = nn.Sequential(ConvNormAct(48, 32), nn.Conv2d(32, 1, 1))

    def forward(self, image):
        x0 = self.features[0](image)
        x1 = self.features[1](x0)
        x2 = self.features[2](x1)
        x3 = self.features[3](x2)
        x4 = self.features[4](x3)
        x5 = self.features[5](x4)
        x6 = self.features[6](x5)
        x7 = self.features[7](x6)
        x8 = self.features[8](x7)
        x9 = self.features[9](x8)
        x10 = self.features[10](x9)
        x11 = self.features[11](x10)
        x12 = self.features[12](x11)
        x = self.up32(x12, x7)
        x = self.up64(x, x2)
        x = self.up128(x, x1)
        x = self.up256(x, x0)
        x = F.interpolate(x, size=image.shape[-2:], mode="bilinear", align_corners=False)
        return self.final_up(x)


class MobileNetV3LargeUNet(nn.Module):
    """MobileNetV3-Large encoder with a compact multi-scale U-Net decoder."""

    def __init__(self) -> None:
        super().__init__()
        self.features = mobilenet_v3_large(weights=None).features
        self.up32 = UpBlock(960, 80, 160)
        self.up16 = UpBlock(160, 40, 96)
        self.up8 = UpBlock(96, 24, 64)
        self.up4 = UpBlock(64, 16, 48)
        self.final_up = nn.Sequential(ConvNormAct(48, 32), nn.Conv2d(32, 1, 1))

    def forward(self, image):
        x0 = self.features[0](image)  # 1/2 resolution, 16 channels
        x1 = self.features[1](x0)
        x2 = self.features[2](x1)     # 1/4 resolution, 24 channels
        x3 = self.features[3](x2)
        x4 = self.features[4](x3)     # 1/8 resolution, 40 channels
        x5 = self.features[5](x4)
        x6 = self.features[6](x5)
        x7 = self.features[7](x6)     # 1/16 resolution, 80 channels
        x8 = self.features[8](x7)
        x9 = self.features[9](x8)
        x10 = self.features[10](x9)
        x11 = self.features[11](x10)
        x12 = self.features[12](x11)
        x13 = self.features[13](x12)
        x14 = self.features[14](x13)
        x15 = self.features[15](x14)
        x16 = self.features[16](x15)  # 1/32 resolution, 960 channels
        x = self.up32(x16, x7)
        x = self.up16(x, x4)
        x = self.up8(x, x2)
        x = self.up4(x, x0)
        x = F.interpolate(x, size=image.shape[-2:], mode="bilinear", align_corners=False)
        return self.final_up(x)


def build_segmentation_model(variant: str) -> nn.Module:
    if variant == "mobilenet_v3_small":
        return MobileNetV3SmallUNet()
    if variant == "mobilenet_v3_large":
        return MobileNetV3LargeUNet()
    raise ValueError(f"Unsupported segmentation model variant: {variant}")
