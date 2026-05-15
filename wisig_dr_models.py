from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.complexcnn import ComplexCNNClassifier, ComplexCNNFeatureExtractor, ComplexConv


IMAGE_SHAPE: Tuple[int, int] = (16, 16)
SIGNAL_LENGTH = 256


def iq_to_time_iq_image(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 4:
        if x.shape[1] == 1 and x.shape[2:] == (SIGNAL_LENGTH, 2):
            return x
        raise ValueError(f"Expected x shaped (N,1,256,2) or (N,2,256), got {tuple(x.shape)}")
    if x.dim() != 3 or x.shape[1:] != (2, SIGNAL_LENGTH):
        raise ValueError(f"Expected x shaped (N,2,256), got {tuple(x.shape)}")
    return x.permute(0, 2, 1).unsqueeze(1).contiguous()


def time_iq_image_to_iq(x: torch.Tensor) -> torch.Tensor:
    if x.dim() != 4 or x.shape[1:] != (1, SIGNAL_LENGTH, 2):
        raise ValueError(f"Expected image shaped (N,1,256,2), got {tuple(x.shape)}")
    return x[:, 0].permute(0, 2, 1).contiguous()


def iq_to_image(x: torch.Tensor, image_shape: Tuple[int, int] = IMAGE_SHAPE) -> torch.Tensor:
    if x.dim() == 4:
        if x.shape[1] == 1 and x.shape[-1] == 2:
            x = x[:, 0].permute(0, 2, 1)
        else:
            raise ValueError(f"Expected x shaped (N,1,T,2) or (N,2,T), got {tuple(x.shape)}")
    if x.dim() != 3 or x.shape[1] != 2:
        raise ValueError(f"Expected x shaped (N,2,T), got {tuple(x.shape)}")

    n, _, length = x.shape
    height, width = image_shape
    if length != height * width:
        raise ValueError(f"Signal length {length} cannot reshape to {image_shape}")
    return x.contiguous().view(n, 2, height, width)


def image_to_iq(x: torch.Tensor) -> torch.Tensor:
    if x.dim() != 4 or x.shape[1] != 2:
        raise ValueError(f"Expected image shaped (N,2,H,W), got {tuple(x.shape)}")
    return x.contiguous().view(x.shape[0], 2, -1)


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, mid_channels: int | None = None):
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class Down(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, bilinear: bool = True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        diff_y = x2.size(2) - x1.size(2)
        diff_x = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])
        return self.conv(torch.cat([x2, x1], dim=1))


class OutConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class WisigBaseCLF2(nn.Module):
    def __init__(self, in_channels: int = 2, out_dim: int = 512, d: int = 18):
        super().__init__()
        self.main_module = nn.Sequential(
            nn.Conv2d(in_channels, d, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(d),
            nn.LeakyReLU(0.2),
            nn.Conv2d(d, d * 2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(d * 2),
            nn.LeakyReLU(0.2),
            nn.Conv2d(d * 2, d * 4, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(d * 4),
            nn.LeakyReLU(0.2),
            nn.Conv2d(d * 4, d * 8, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(d * 8),
            nn.LeakyReLU(0.2),
            nn.Conv2d(d * 8, d * 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(d * 16),
            nn.LeakyReLU(0.2),
            nn.Conv2d(d * 16, d * 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(d * 32),
            nn.LeakyReLU(0.2),
            nn.Conv2d(d * 32, out_dim, kernel_size=(2, 2), stride=1, padding=0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        return self.main_module(iq_to_image(x)).view(n, -1)


class WisigCLFSoftmax(nn.Module):
    def __init__(self, out_channels: int = 6, d2: int = 18, z_dim: int = 512):
        super().__init__()
        self.main_module = WisigBaseCLF2(2, out_dim=z_dim, d=d2)
        self.output = nn.Linear(z_dim, out_channels)

    def forward(self, x: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        del labels
        return self.output(self.features(x))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.main_module.features(x)


class L2SoftmaxHead(nn.Module):
    def __init__(self, in_features: int, out_features: int, scale: float = 10.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.scale = scale
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.normalize(x), F.normalize(self.weight)) * self.scale


class ComplexCNNL2SoftmaxClassifier(nn.Module):
    def __init__(self, num_classes: int = 6, z_dim: int = 512, width: int = 64):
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
        self.output = L2SoftmaxHead(z_dim, num_classes, scale=10.0)
        self.feature_dim = z_dim

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.project(self.feature_extractor(x))

    def forward(self, x: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        del labels
        return self.output(self.features(x))


class WisigCLFL2Softmax(nn.Module):
    def __init__(self, out_channels: int = 6, d2: int = 18, z_dim: int = 512):
        super().__init__()
        self.main_module = WisigBaseCLF2(2, out_dim=z_dim, d=d2)
        self.output = L2SoftmaxHead(z_dim, out_channels, scale=10.0)

    def forward(self, x: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        del labels
        return self.output(self.features(x))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.main_module.features(x)


class TimeIQBaseCLF(nn.Module):
    def __init__(self, out_dim: int = 512, base_channels: int = 8):
        super().__init__()
        c = base_channels
        self.conv = nn.Sequential(
            nn.Conv2d(1, c, kernel_size=(3, 2), stride=1, padding="same"),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(c, c * 2, kernel_size=(3, 2), stride=1, padding="same"),
            nn.BatchNorm2d(c * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(c * 2, c * 2, kernel_size=(3, 2), stride=1, padding="same"),
            nn.BatchNorm2d(c * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(c * 2, c * 4, kernel_size=(3, 1), stride=1, padding="same"),
            nn.BatchNorm2d(c * 4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(c * 4, c * 2, kernel_size=(3, 1), stride=1, padding="same"),
            nn.BatchNorm2d(c * 2),
            nn.ReLU(inplace=True),
        )
        self.feature = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c * 2 * 16, out_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(p=0.5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.feature(self.conv(iq_to_time_iq_image(x)))


class TimeIQCLFSoftmax(nn.Module):
    def __init__(self, out_channels: int = 6, base_channels: int = 8, z_dim: int = 512):
        super().__init__()
        self.main_module = TimeIQBaseCLF(out_dim=z_dim, base_channels=base_channels)
        self.output = nn.Linear(z_dim, out_channels)

    def forward(self, x: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        del labels
        return self.output(self.features(x))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.main_module.features(x)


class TimeIQCLFL2Softmax(nn.Module):
    def __init__(self, out_channels: int = 6, base_channels: int = 8, z_dim: int = 512):
        super().__init__()
        self.main_module = TimeIQBaseCLF(out_dim=z_dim, base_channels=base_channels)
        self.output = L2SoftmaxHead(z_dim, out_channels, scale=10.0)

    def forward(self, x: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        del labels
        return self.output(self.features(x))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.main_module.features(x)


class LatentTimeIQVarEncoder(nn.Module):
    def __init__(self, z_var_dim: int = 128, base_channels: int = 8):
        super().__init__()
        self.encoder = TimeIQBaseCLF(out_dim=z_var_dim, base_channels=base_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder.features(x)


class LatentComplexCNNVarEncoder(nn.Module):
    def __init__(self, z_var_dim: int = 512, width: int = 64):
        super().__init__()
        self.feature_extractor = ComplexCNNFeatureExtractor(width=width)
        raw_dim = self.feature_extractor.out_dim
        if z_var_dim == raw_dim:
            self.project = nn.Identity()
        else:
            self.project = nn.Sequential(
                nn.Linear(raw_dim, z_var_dim),
                nn.ReLU(inplace=True),
            )
        self.feature_dim = z_var_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.project(self.feature_extractor(x))


class FiLM1d(nn.Module):
    def __init__(self, cond_dim: int, channels: int):
        super().__init__()
        self.affine = nn.Linear(cond_dim, channels * 2)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.affine(cond).chunk(2, dim=1)
        return x * (1.0 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)


class ComplexFiLMResidualBlock(nn.Module):
    def __init__(self, complex_channels: int, cond_dim: int):
        super().__init__()
        real_channels = complex_channels * 2
        self.conv1 = ComplexConv(complex_channels, complex_channels, kernel_size=3, padding=1)
        self.norm1 = nn.BatchNorm1d(real_channels)
        self.film1 = FiLM1d(cond_dim, real_channels)
        self.conv2 = ComplexConv(complex_channels, complex_channels, kernel_size=3, padding=1)
        self.norm2 = nn.BatchNorm1d(real_channels)
        self.film2 = FiLM1d(cond_dim, real_channels)
        self.activation = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.activation(self.film1(self.norm1(self.conv1(x)), cond))
        x = self.film2(self.norm2(self.conv2(x)), cond)
        return self.activation(x + residual)


class ComplexFiLMUpsampleBlock(nn.Module):
    def __init__(self, in_complex_channels: int, out_complex_channels: int, cond_dim: int):
        super().__init__()
        self.proj = ComplexConv(in_complex_channels, out_complex_channels, kernel_size=3, padding=1)
        self.norm = nn.BatchNorm1d(out_complex_channels * 2)
        self.film = FiLM1d(cond_dim, out_complex_channels * 2)
        self.residual = ComplexFiLMResidualBlock(out_complex_channels, cond_dim)
        self.activation = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="linear", align_corners=True)
        x = self.activation(self.film(self.norm(self.proj(x)), cond))
        return self.residual(x, cond)


class LatentSignalGenerator(nn.Module):
    def __init__(self, z_id_dim: int = 512, z_var_dim: int = 128, hidden_channels: int = 128):
        super().__init__()
        complex_channels = max(hidden_channels // 2, 8)
        c1 = complex_channels
        c2 = max(complex_channels // 2, 8)
        c3 = max(complex_channels // 4, 8)
        c4 = max(complex_channels // 8, 8)
        cond_in_dim = z_id_dim + z_var_dim
        cond_dim = max(hidden_channels * 2, 128)
        self.complex_channels = complex_channels
        self.condition = nn.Sequential(
            nn.Linear(cond_in_dim, cond_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(cond_dim, cond_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.latent = nn.Sequential(
            nn.Linear(cond_in_dim, complex_channels * 2 * 16),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.stem = ComplexFiLMResidualBlock(c1, cond_dim)
        self.up1 = ComplexFiLMUpsampleBlock(c1, c1, cond_dim)
        self.up2 = ComplexFiLMUpsampleBlock(c1, c2, cond_dim)
        self.up3 = ComplexFiLMUpsampleBlock(c2, c3, cond_dim)
        self.up4 = ComplexFiLMUpsampleBlock(c3, c4, cond_dim)
        self.out = ComplexConv(c4, 1, kernel_size=3, padding=1)
        self.direct_signal = nn.Linear(cond_in_dim, 2 * SIGNAL_LENGTH)

    def forward(self, z_id: torch.Tensor, z_var: torch.Tensor) -> torch.Tensor:
        z = torch.cat([z_id, z_var], dim=1)
        cond = self.condition(z)
        x = self.latent(z).view(z.shape[0], self.complex_channels * 2, 16)
        x = self.stem(x, cond)
        x = self.up1(x, cond)
        x = self.up2(x, cond)
        x = self.up3(x, cond)
        x = self.up4(x, cond)
        return self.out(x) + self.direct_signal(z).view(z.shape[0], 2, SIGNAL_LENGTH)


class VarClassifier(nn.Module):
    def __init__(self, z_var_dim: int = 128, num_classes: int = 6):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(z_var_dim, z_var_dim),
            nn.ReLU(inplace=True),
            nn.Linear(z_var_dim, num_classes),
        )

    def forward(self, z_var: torch.Tensor) -> torch.Tensor:
        return self.classifier(z_var)


class WisigSUNet(nn.Module):
    def __init__(self, n_channels: int = 2, n_classes: int = 2, bilinear: bool = True, noise_std: float = 1.0):
        super().__init__()
        self.noise_std = noise_std
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_img = iq_to_image(x)
        x1 = self.inc(x_img)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        if self.noise_std > 0:
            x5 = x5 + torch.randn_like(x5) * self.noise_std
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return image_to_iq(self.outc(x))


class TimeDown(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d((2, 1)),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.maxpool_conv(x)


class TimeUp(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, bilinear: bool = True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=(2, 1), mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=(2, 1), stride=(2, 1))
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        diff_y = x2.size(2) - x1.size(2)
        diff_x = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])
        return self.conv(torch.cat([x2, x1], dim=1))


class TimeIQSUNet(nn.Module):
    def __init__(self, n_channels: int = 1, n_classes: int = 1, bilinear: bool = True, noise_std: float = 1.0):
        super().__init__()
        self.noise_std = noise_std
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = TimeDown(64, 128)
        self.down2 = TimeDown(128, 256)
        self.down3 = TimeDown(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = TimeDown(512, 1024 // factor)
        self.up1 = TimeUp(1024, 512 // factor, bilinear)
        self.up2 = TimeUp(512, 256 // factor, bilinear)
        self.up3 = TimeUp(256, 128 // factor, bilinear)
        self.up4 = TimeUp(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_img = iq_to_time_iq_image(x)
        x1 = self.inc(x_img)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        if self.noise_std > 0:
            x5 = x5 + torch.randn_like(x5) * self.noise_std
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return time_iq_image_to_iq(self.outc(x))


class TimeIQSUNetZ(nn.Module):
    def __init__(self, n_channels: int = 1, n_latents: int = 512, n_classes: int = 1, bilinear: bool = True):
        super().__init__()
        factor = 2 if bilinear else 1
        self.bottleneck_channels = 1024 // factor
        self.bottleneck_shape = (self.bottleneck_channels, 16, 2)
        self.latent2hidden = nn.Linear(n_latents, self.bottleneck_channels * 16 * 2)
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = TimeDown(64, 128)
        self.down2 = TimeDown(128, 256)
        self.down3 = TimeDown(256, 512)
        self.down4 = TimeDown(512, self.bottleneck_channels)
        self.up1 = TimeUp(1024, 512 // factor, bilinear)
        self.up2 = TimeUp(512, 256 // factor, bilinear)
        self.up3 = TimeUp(256, 128 // factor, bilinear)
        self.up4 = TimeUp(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        x_img = iq_to_time_iq_image(x)
        x1 = self.inc(x_img)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        z_hidden = self.latent2hidden(z).view_as(x5)
        x = self.up1(x5 + z_hidden, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return time_iq_image_to_iq(self.outc(x))


class WisigSUNetZ(nn.Module):
    def __init__(self, n_channels: int = 2, n_latents: int = 512, n_classes: int = 2, bilinear: bool = True):
        super().__init__()
        factor = 2 if bilinear else 1
        bottleneck_channels = 1024 // factor
        self.latent2hidden = nn.Linear(n_latents, bottleneck_channels)
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, bottleneck_channels)
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        x_img = iq_to_image(x)
        x1 = self.inc(x_img)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        z_hidden = self.latent2hidden(z).view_as(x5)
        x = self.up1(x5 + z_hidden, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return image_to_iq(self.outc(x))


def build_wisig_f_model(
    *,
    num_classes: int = 6,
    z_dim: int = 512,
    d2: int = 18,
    base_channels: int = 8,
    classifier: str = "l2softmax",
    input_layout: str = "time_iq",
    f_backbone: str | None = None,
) -> nn.Module:
    backbone = f_backbone or input_layout
    if backbone == "complexcnn":
        if classifier == "l2softmax":
            return ComplexCNNL2SoftmaxClassifier(num_classes=num_classes, z_dim=z_dim)
        if classifier == "softmax":
            return ComplexCNNClassifier(num_classes=num_classes, z_dim=z_dim)
    if backbone == "time_iq":
        if classifier == "l2softmax":
            return TimeIQCLFL2Softmax(out_channels=num_classes, base_channels=base_channels, z_dim=z_dim)
        if classifier == "softmax":
            return TimeIQCLFSoftmax(out_channels=num_classes, base_channels=base_channels, z_dim=z_dim)
    elif backbone == "square":
        if classifier == "l2softmax":
            return WisigCLFL2Softmax(out_channels=num_classes, d2=d2, z_dim=z_dim)
        if classifier == "softmax":
            return WisigCLFSoftmax(out_channels=num_classes, d2=d2, z_dim=z_dim)
    else:
        raise ValueError(f"Unknown f_backbone/input_layout={backbone!r}")
    raise ValueError(f"Unknown classifier={classifier!r}")


def build_wisig_dr_rff_models(
    *,
    num_classes: int = 6,
    z_dim: int = 512,
    d2: int = 18,
    base_channels: int = 8,
    classifier: str = "l2softmax",
    input_layout: str = "time_iq",
    f_backbone: str | None = None,
    include_qg: bool = True,
) -> Dict[str, nn.Module]:
    f_model = build_wisig_f_model(
        num_classes=num_classes,
        z_dim=z_dim,
        d2=d2,
        base_channels=base_channels,
        classifier=classifier,
        input_layout=input_layout,
        f_backbone=f_backbone,
    )
    models: Dict[str, nn.Module] = {"F": f_model}
    if include_qg:
        if input_layout == "time_iq":
            models.update({"Q": TimeIQSUNet(1, 1), "G": TimeIQSUNetZ(1, z_dim, 1)})
        elif input_layout == "square":
            models.update({"Q": WisigSUNet(2, 2), "G": WisigSUNetZ(2, z_dim, 2)})
        else:
            raise ValueError(f"Unknown input_layout={input_layout!r}")
    return models


def build_wisig_latent_qg_models(
    *,
    num_classes: int = 6,
    z_dim: int = 512,
    z_var_dim: int | None = None,
    d2: int = 18,
    base_channels: int = 8,
    classifier: str = "l2softmax",
    input_layout: str = "time_iq",
    f_backbone: str | None = None,
) -> Dict[str, nn.Module]:
    if input_layout != "time_iq":
        raise ValueError("Latent-QG currently supports input_layout='time_iq' only")
    z_var_dim = z_dim if z_var_dim is None else z_var_dim
    f_model = build_wisig_f_model(
        num_classes=num_classes,
        z_dim=z_dim,
        d2=d2,
        base_channels=base_channels,
        classifier=classifier,
        input_layout=input_layout,
        f_backbone=f_backbone or "complexcnn",
    )
    return {
        "F": f_model,
        "Q": LatentComplexCNNVarEncoder(z_var_dim=z_var_dim),
        "G": LatentSignalGenerator(z_id_dim=z_dim, z_var_dim=z_var_dim),
        "C_var": VarClassifier(z_var_dim=z_var_dim, num_classes=num_classes),
    }
