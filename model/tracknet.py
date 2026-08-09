"""
TrackNetV2 architecture for high-speed small-object (ball) tracking.

Reference design: VGG16-style encoder + decoder ("DeepLabV3-free" U-Net style
skip connections), taking a stack of `seq_len` consecutive RGB frames as input
and producing `seq_len` per-frame heatmaps as output. This is the same core
design used by TrackNetV2 for badminton/tennis/table-tennis ball tracking.

Input:  (B, 3*seq_len, H, W)   -- seq_len RGB frames concatenated on channel dim
Output: (B, seq_len, H, W)     -- one probability heatmap per input frame
"""

import torch
import torch.nn as nn


def conv_block(in_ch, out_ch, num_convs=2):
    layers = []
    for i in range(num_convs):
        layers.append(nn.Conv2d(in_ch if i == 0 else out_ch, out_ch, kernel_size=3, padding=1))
        layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class TrackNetV2(nn.Module):
    """
    seq_len: number of consecutive frames stacked as input/output (TrackNetV2 default = 3)
    """

    def __init__(self, seq_len: int = 3, base_channels: int = 64):
        super().__init__()
        self.seq_len = seq_len
        in_ch = 3 * seq_len

        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8

        # ---------------- Encoder (VGG16-ish) ----------------
        self.enc1 = conv_block(in_ch, c1, num_convs=2)      # -> H, W
        self.pool1 = nn.MaxPool2d(2)                        # -> H/2

        self.enc2 = conv_block(c1, c2, num_convs=2)         # -> H/2
        self.pool2 = nn.MaxPool2d(2)                        # -> H/4

        self.enc3 = conv_block(c2, c3, num_convs=3)         # -> H/4
        self.pool3 = nn.MaxPool2d(2)                        # -> H/8

        self.bottleneck = conv_block(c3, c4, num_convs=3)   # -> H/8

        # ---------------- Decoder with skip connections ----------------
        self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec3 = conv_block(c4 + c3, c3, num_convs=3)    # -> H/4

        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec2 = conv_block(c3 + c2, c2, num_convs=2)    # -> H/2

        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = conv_block(c2 + c1, c1, num_convs=2)    # -> H

        self.out_conv = nn.Conv2d(c1, seq_len, kernel_size=1)
        self.out_act = nn.Sigmoid()

    def forward(self, x):
        # x: (B, 3*seq_len, H, W)
        e1 = self.enc1(x)
        p1 = self.pool1(e1)

        e2 = self.enc2(p1)
        p2 = self.pool2(e2)

        e3 = self.enc3(p2)
        p3 = self.pool3(e3)

        b = self.bottleneck(p3)

        d3 = self.up3(b)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        out = self.out_conv(d1)
        out = self.out_act(out)
        return out  # (B, seq_len, H, W) heatmaps in [0, 1]


def weighted_binary_crossentropy(pred, target, pos_weight: float = 100.0, eps: float = 1e-7):
    """
    TrackNetV2 uses a weighted BCE loss because ball pixels are extremely
    sparse (a few pixels out of ~ H*W). pos_weight up-weights the rare
    positive (ball) pixels.
    """
    pred = torch.clamp(pred, eps, 1 - eps)
    loss = -(pos_weight * target * torch.log(pred) + (1 - target) * torch.log(1 - pred))
    return loss.mean()


if __name__ == "__main__":
    model = TrackNetV2(seq_len=3)
    dummy = torch.randn(2, 9, 288, 512)
    out = model(dummy)
    print("Output shape:", out.shape)  # (2, 3, 288, 512)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {n_params:,}")
