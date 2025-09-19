import torch
import torch.nn as nn

class ConvBNAct1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.SiLU()
        )

    def forward(self, x):
        return self.conv(x)

class C2f1D(nn.Module):
    def __init__(self, in_channels, out_channels, n=1):
        super().__init__()
        hidden_channels = out_channels // 2
        self.cv1 = ConvBNAct1D(in_channels, hidden_channels, 1, 1, 0)
        self.cv2 = ConvBNAct1D(in_channels, hidden_channels, 1, 1, 0)
        self.blocks = nn.Sequential(*[ConvBNAct1D(hidden_channels, hidden_channels) for _ in range(n)])
        self.cv3 = ConvBNAct1D(2 * hidden_channels, out_channels, 1, 1, 0)

    def forward(self, x):
        y1 = self.cv1(x)
        y2 = self.cv2(x)
        y2 = self.blocks(y2)
        return self.cv3(torch.cat((y1, y2), dim=1))

class YOLOv8_1D(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.stem = ConvBNAct1D(12, 32, 3, 1)
        self.down1 = ConvBNAct1D(32, 64, 3, 2)
        self.block1 = C2f1D(64, 64, n=1)

        self.down2 = ConvBNAct1D(64, 128, 3, 2)
        self.block2 = C2f1D(128, 128, n=2)

        self.down3 = ConvBNAct1D(128, 256, 3, 2)
        self.block3 = C2f1D(256, 256, n=2)

        self.upsample1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv_up1 = ConvBNAct1D(256, 128)

        self.upsample2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv_up2 = ConvBNAct1D(128, 64)

        self.head = nn.Conv1d(64, num_classes, kernel_size=1)

    def forward(self, x):
        x = self.stem(x)
        x = self.down1(x)
        x = self.block1(x)
        x = self.down2(x)
        x = self.block2(x)
        x = self.down3(x)
        x = self.block3(x)
        x = self.upsample1(x)
        x = self.conv_up1(x)
        x = self.upsample2(x)
        x = self.conv_up2(x)
        x = nn.functional.interpolate(x, size=5000, mode='nearest')
        x = self.head(x)
        x = x.permute(0, 2, 1)
        return x
