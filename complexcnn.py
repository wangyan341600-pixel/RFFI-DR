from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ComplexConv(nn.Module):
    """Complex-valued 1D convolution used by the TFMix WiSig backbone."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.conv_re = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )
        self.conv_im = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3 or x.shape[1] % 2 != 0:
            raise ValueError(f"Expected complex tensor shaped (N,2*C,T), got {tuple(x.shape)}")
        half = x.shape[1] // 2
        x_real = x[:, :half, :]
        x_imag = x[:, half:, :]
        real = self.conv_re(x_real) - self.conv_im(x_imag)
        imag = self.conv_re(x_imag) + self.conv_im(x_real)
        return torch.cat((real, imag), dim=1)


class ComplexCNNFeatureExtractor(nn.Module):
    """TFMix 9-layer ComplexCNN feature extractor for WiSig IQ signals."""

    def __init__(self, width: int = 64):
        super().__init__()
        self.conv1 = ComplexConv(in_channels=1, out_channels=width, kernel_size=3)
        self.batchnorm1 = nn.BatchNorm1d(num_features=width * 2)
        self.maxpool1 = nn.MaxPool1d(kernel_size=2)

        self.conv2 = ComplexConv(in_channels=width, out_channels=width, kernel_size=3)
        self.batchnorm2 = nn.BatchNorm1d(num_features=width * 2)
        self.maxpool2 = nn.MaxPool1d(kernel_size=2)

        self.conv3 = ComplexConv(in_channels=width, out_channels=width, kernel_size=3)
        self.batchnorm3 = nn.BatchNorm1d(num_features=width * 2)
        self.maxpool3 = nn.MaxPool1d(kernel_size=2)

        self.conv4 = ComplexConv(in_channels=width, out_channels=width, kernel_size=3)
        self.batchnorm4 = nn.BatchNorm1d(num_features=width * 2)
        self.maxpool4 = nn.MaxPool1d(kernel_size=2)

        self.conv5 = ComplexConv(in_channels=width, out_channels=width, kernel_size=3)
        self.batchnorm5 = nn.BatchNorm1d(num_features=width * 2)
        self.maxpool5 = nn.MaxPool1d(kernel_size=2)

        self.conv6 = ComplexConv(in_channels=width, out_channels=width, kernel_size=3)
        self.batchnorm6 = nn.BatchNorm1d(num_features=width * 2)
        self.maxpool6 = nn.MaxPool1d(kernel_size=2)

        self.conv7 = ComplexConv(in_channels=width, out_channels=width, kernel_size=3, padding=1)
        self.batchnorm7 = nn.BatchNorm1d(num_features=width * 2)

        self.conv8 = ComplexConv(in_channels=width, out_channels=width, kernel_size=3, padding=1)
        self.batchnorm8 = nn.BatchNorm1d(num_features=width * 2)

        self.conv9 = ComplexConv(in_channels=width, out_channels=width, kernel_size=3, padding=1)
        self.batchnorm9 = nn.BatchNorm1d(num_features=width * 2)
        self.flatten = nn.Flatten()
        self.out_dim = width * 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4 and x.shape[1] == 1 and x.shape[-1] == 2:
            x = x[:, 0].permute(0, 2, 1).contiguous()
        if x.dim() != 3 or x.shape[1] != 2:
            raise ValueError(f"Expected IQ tensor shaped (N,2,T), got {tuple(x.shape)}")

        x = self.maxpool1(self.batchnorm1(F.relu(self.conv1(x))))
        x = self.maxpool2(self.batchnorm2(F.relu(self.conv2(x))))
        x = self.maxpool3(self.batchnorm3(F.relu(self.conv3(x))))
        x = self.maxpool4(self.batchnorm4(F.relu(self.conv4(x))))
        x = self.maxpool5(self.batchnorm5(F.relu(self.conv5(x))))
        x = self.maxpool6(self.batchnorm6(F.relu(self.conv6(x))))
        x = self.batchnorm7(F.relu(self.conv7(x)))
        x = self.batchnorm8(F.relu(self.conv8(x)))
        x = self.batchnorm9(F.relu(self.conv9(x)))
        return self.flatten(x)


class ComplexCNNClassifier(nn.Module):
    """F module wrapper with the same public API as the DR-RFF classifiers."""

    def __init__(self, num_classes: int = 6, z_dim: int = 256, width: int = 64):
        super().__init__()
        self.feature_extractor = ComplexCNNFeatureExtractor(width=width)
        raw_dim = self.feature_extractor.out_dim
        if z_dim == raw_dim:
            self.project = nn.Identity()
        else:
            self.project = nn.Sequential(
                nn.Linear(raw_dim, z_dim),
                nn.ReLU(inplace=True),
            )
        self.classifier = nn.Sequential(
            nn.Linear(z_dim, z_dim),
            nn.Linear(z_dim, z_dim),
            nn.Linear(z_dim, num_classes),
        )
        self.feature_dim = z_dim

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.project(self.feature_extractor(x))

    def forward(self, x: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        del labels
        return self.classifier(self.features(x))
