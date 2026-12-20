from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class TorchModelConfig:
    input_shape: tuple[int, int, int] = (47, 29, 18)
    kernel: int = 3
    filters: int = 32
    multiplier: int = 2
    depth: int = 4
    groups: int = 8
    num_dense: int = 2
    num_fc: int = 1024
    dropout_rate: float = 0.0
    use_dropout: bool = False


class Conv3dBlock(nn.Module):
    def __init__(self, channels_in, channels_out, kernel, *, downsample=False):
        super().__init__()
        self.conv = nn.Conv3d(channels_in, channels_out, kernel, padding=kernel // 2)
        self.activation = nn.Mish()
        self.pool = nn.AvgPool3d(2) if downsample else nn.Identity()

    def forward(self, x):
        return self.pool(self.activation(self.conv(x)))


class ResBlock(nn.Module):
    def __init__(self, channels_in, channels_out, groups):
        super().__init__()
        self.input_res = Conv3dBlock(channels_in, channels_out, 1)
        self.norm1 = nn.GroupNorm(groups, channels_in)
        self.act1 = nn.Mish()
        self.conv1 = Conv3dBlock(channels_in, channels_out, 3)
        self.norm2 = nn.GroupNorm(groups, channels_out)
        self.act2 = nn.Mish()
        self.conv2 = Conv3dBlock(channels_out, channels_out, 3)

    def forward(self, x):
        residual = self.input_res(x)
        out = self.conv1(self.act1(self.norm1(x)))
        return self.conv2(self.act2(self.norm2(out))) + residual


class DeepMReyeBackbone(nn.Module):
    def __init__(self, config: TorchModelConfig):
        super().__init__()
        channels = config.filters
        self.initial = Conv3dBlock(1, channels, config.kernel)
        blocks = []
        for level in range(config.depth):
            width = config.filters * config.multiplier**level
            for _ in range(level):
                blocks.append(ResBlock(channels, width, config.groups))
                channels = width
            if level < config.depth - 1:
                blocks.append(Conv3dBlock(channels, width, 3, downsample=True))
                channels = width
        self.downsample = nn.Sequential(*blocks)
        self.final_norm = nn.GroupNorm(config.groups, channels)
        self.final_activation = nn.Mish()

    def forward(self, x):
        x = self.downsample(self.initial(x))
        return self.final_activation(self.final_norm(x))


class _MREyeModel(nn.Module):
    def __init__(self, cls_num: int, config: TorchModelConfig):
        super().__init__()
        self.cls_num = cls_num
        self.config = config
        self.backbone = DeepMReyeBackbone(config)
        with torch.no_grad():
            volume = torch.zeros(1, 1, *config.input_shape)
            self.out_features = self.backbone(volume).numel()

    def _make_head(self):
        layers = []
        width = self.out_features
        for _ in range(self.config.num_dense):
            layers.extend([nn.Linear(width, self.config.num_fc), nn.Mish()])
            if self.config.use_dropout and self.config.dropout_rate > 0:
                layers.append(nn.Dropout(self.config.dropout_rate))
            width = self.config.num_fc
        layers.append(nn.Linear(width, self.cls_num))
        return nn.Sequential(*layers)


class MREyeRegressModelMoeSep(_MREyeModel):
    def __init__(self, cls_num: int, config: TorchModelConfig):
        super().__init__(cls_num, config)
        self.regressor_mean = self._make_head()
        self.regressor_var = self._make_head()

    def forward(self, x):
        features = self.backbone(x).flatten(1)
        means = self.regressor_mean(features)
        raw_scales = self.regressor_var(features)
        return means, raw_scales


class MREyeClassifyModel(_MREyeModel):
    def __init__(self, cls_num: int, config: TorchModelConfig):
        super().__init__(cls_num, config)
        # Preserve the spelling of the original checkpoint keys.
        self.classifer = self._make_head()

    def forward(self, x):
        return self.classifer(self.backbone(x).flatten(1))
