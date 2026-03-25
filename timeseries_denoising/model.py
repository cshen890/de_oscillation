import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class ChannelLayerNorm(nn.Module):
    """
    Layer normalization applied per-channel on 1D sequences.
    Input shape: (batch, channels, time)
    Normalizes over the time dimension for each channel independently.
    """

    def __init__(self, num_channels: int):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups=num_channels, num_channels=num_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)


class EncoderBlock(nn.Module):
    """Single encoder block: Conv1d -> LayerNorm -> GELU -> Dropout."""

    def __init__(self, in_channels, out_channels, kernel_size, stride, dropout):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding)
        self.norm = ChannelLayerNorm(out_channels)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return self.dropout(self.act(self.norm(self.conv(x))))


class DecoderBlock(nn.Module):
    """Single decoder block: ConvTranspose1d -> LayerNorm -> GELU -> Dropout."""

    def __init__(self, in_channels, out_channels, kernel_size, stride, dropout, is_final=False):
        super().__init__()
        padding = (kernel_size - 1) // 2
        output_padding = stride - 1 if stride > 1 else 0
        self.deconv = nn.ConvTranspose1d(
            in_channels, out_channels, kernel_size, stride, padding, output_padding
        )
        self.is_final = is_final
        if not is_final:
            self.norm = ChannelLayerNorm(out_channels)
            self.act = nn.GELU()
            self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        x = self.deconv(x)
        if not self.is_final:
            x = self.dropout(self.act(self.norm(x)))
        return x


class TimeseriesDenoisingModel(nn.Module):
    """
    Demucs-inspired encoder-decoder model for timeseries denoising.

    改动说明 (v2):
      - 新增 output_channels 参数: 输入 22ch, 输出可以是 6ch
      - decoder 最后一层输出 output_channels 而不是 input_channels
      - 其余结构不变

    Args:
        input_channels: Number of input channels (e.g. 22)
        output_channels: Number of output channels (e.g. 6). If None, same as input.
        hidden_channels: List of hidden channel sizes for encoder layers
        kernel_sizes: List of kernel sizes for each layer
        strides: List of stride values for each layer
        bottleneck_channels: Number of channels in bottleneck layer
        use_skip_connections: Whether to use skip connections (U-Net style)
        dropout: Dropout probability
    """

    def __init__(
        self,
        input_channels: int = 22,
        output_channels: Optional[int] = None,
        hidden_channels: List[int] = [64, 128, 256, 512],
        kernel_sizes: List[int] = [8, 8, 8, 9],
        strides: List[int] = [2, 2, 2, 1],
        bottleneck_channels: int = 256,
        use_skip_connections: bool = False,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.input_channels = input_channels
        self.output_channels = output_channels if output_channels is not None else input_channels
        self.hidden_channels = hidden_channels
        self.use_skip_connections = use_skip_connections

        assert len(hidden_channels) == len(kernel_sizes) == len(strides)

        # Encoder
        self.encoder = nn.ModuleList()
        in_ch = input_channels
        for out_ch, ks, st in zip(hidden_channels, kernel_sizes, strides):
            self.encoder.append(EncoderBlock(in_ch, out_ch, ks, st, dropout))
            in_ch = out_ch

        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv1d(hidden_channels[-1], bottleneck_channels, kernel_size=3, stride=1, padding=1),
            ChannelLayerNorm(bottleneck_channels),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )

        # Decoder — 最后一层输出 self.output_channels
        decoder_out_channels = hidden_channels[::-1][1:] + [self.output_channels]
        decoder_in_channels = [bottleneck_channels] + hidden_channels[::-1][1:]

        self.decoder = nn.ModuleList()
        for i in range(len(hidden_channels)):
            idx = len(hidden_channels) - 1 - i
            ks = kernel_sizes[idx]
            st = strides[idx]
            dec_in = decoder_in_channels[i]
            dec_out = decoder_out_channels[i]
            is_final = (i == len(hidden_channels) - 1)
            self.decoder.append(DecoderBlock(dec_in, dec_out, ks, st, dropout, is_final))

        if self.use_skip_connections:
            self._rebuild_decoder_for_skip(
                bottleneck_channels, hidden_channels, kernel_sizes, strides, dropout
            )

        self._initialize_weights()

    def _rebuild_decoder_for_skip(self, bottleneck_channels, hidden_channels,
                                  kernel_sizes, strides, dropout):
        """Rebuild decoder with skip connection channel concatenation."""
        self.decoder = nn.ModuleList()
        n = len(hidden_channels)

        dec_channels = [bottleneck_channels]
        for i in range(1, n):
            dec_channels.append(hidden_channels[n - 1 - i])
        dec_channels.append(self.output_channels)

        for i in range(n):
            idx = n - 1 - i
            ks = kernel_sizes[idx]
            st = strides[idx]
            in_ch = dec_channels[i]
            out_ch = dec_channels[i + 1]
            is_final = (i == n - 1)

            if i > 0:
                skip_ch = hidden_channels[idx]
                in_ch = in_ch + skip_ch

            self.decoder.append(DecoderBlock(in_ch, out_ch, ks, st, dropout, is_final))

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.ConvTranspose1d)):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_size = x.shape[-1]

        encoder_outputs = []
        for i, layer in enumerate(self.encoder):
            if self.use_skip_connections:
                encoder_outputs.append(x)
            x = layer(x)

        x = self.bottleneck(x)

        for i, layer in enumerate(self.decoder):
            if self.use_skip_connections and i > 0 and encoder_outputs:
                skip_idx = len(encoder_outputs) - 1 - i
                if 0 <= skip_idx < len(encoder_outputs):
                    skip = encoder_outputs[skip_idx]
                    if x.shape[-1] != skip.shape[-1]:
                        if x.shape[-1] < skip.shape[-1]:
                            skip = skip[:, :, :x.shape[-1]]
                        else:
                            x = x[:, :, :skip.shape[-1]]
                    x = torch.cat([x, skip], dim=1)
            x = layer(x)

        if x.shape[-1] != original_size:
            if x.shape[-1] > original_size:
                x = x[:, :, :original_size]
            else:
                x = F.pad(x, (0, original_size - x.shape[-1]))

        return x

    def get_model_info(self) -> dict:
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "input_channels": self.input_channels,
            "output_channels": self.output_channels,
            "hidden_channels": self.hidden_channels,
            "use_skip_connections": self.use_skip_connections,
            "encoder_layers": len(self.encoder),
            "decoder_layers": len(self.decoder),
        }


class CompactDenoisingModel(nn.Module):
    """Compact version with LayerNorm and Dropout."""

    def __init__(self, input_channels=22, output_channels=None,
                 hidden_channels=[32, 64, 128], dropout=0.1):
        super().__init__()
        self.output_channels = output_channels if output_channels is not None else input_channels

        self.encoder = nn.Sequential(
            nn.Conv1d(input_channels, hidden_channels[0], kernel_size=8, stride=2, padding=3),
            ChannelLayerNorm(hidden_channels[0]), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(hidden_channels[0], hidden_channels[1], kernel_size=8, stride=2, padding=3),
            ChannelLayerNorm(hidden_channels[1]), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(hidden_channels[1], hidden_channels[2], kernel_size=8, stride=2, padding=3),
            ChannelLayerNorm(hidden_channels[2]), nn.GELU(),
        )
        self.bottleneck = nn.Sequential(
            nn.Conv1d(hidden_channels[2], hidden_channels[2] // 2, kernel_size=3, padding=1),
            ChannelLayerNorm(hidden_channels[2] // 2), nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(hidden_channels[2] // 2, hidden_channels[1],
                               kernel_size=8, stride=2, padding=3, output_padding=1),
            ChannelLayerNorm(hidden_channels[1]), nn.GELU(), nn.Dropout(dropout),
            nn.ConvTranspose1d(hidden_channels[1], hidden_channels[0],
                               kernel_size=8, stride=2, padding=3, output_padding=1),
            ChannelLayerNorm(hidden_channels[0]), nn.GELU(), nn.Dropout(dropout),
            nn.ConvTranspose1d(hidden_channels[0], self.output_channels,
                               kernel_size=8, stride=2, padding=4, output_padding=1),
        )

    def forward(self, x):
        original_size = x.shape[-1]
        x = self.encoder(x)
        x = self.bottleneck(x)
        x = self.decoder(x)
        if x.shape[-1] != original_size:
            if x.shape[-1] > original_size:
                x = x[:, :, :original_size]
            else:
                x = F.pad(x, (0, original_size - x.shape[-1]))
        return x

    def get_model_info(self) -> dict:
        total_params = sum(p.numel() for p in self.parameters())
        return {"total_parameters": total_params, "output_channels": self.output_channels}


def create_denoising_model(
    model_size: str = "default",
    input_channels: int = 22,
    output_channels: Optional[int] = None,
    use_skip_connections: bool = False,
    dropout: float = 0.1,
) -> nn.Module:
    """
    Factory function to create denoising models.

    Args:
        model_size: "compact", "default", or "large"
        input_channels: Number of input features (22)
        output_channels: Number of output features (6). None = same as input.
        use_skip_connections: Whether to use skip connections
        dropout: Dropout probability
    """
    if model_size == "compact":
        return CompactDenoisingModel(
            input_channels=input_channels, output_channels=output_channels, dropout=dropout
        )
    elif model_size == "default":
        return TimeseriesDenoisingModel(
            input_channels=input_channels, output_channels=output_channels,
            hidden_channels=[64, 128, 256, 512],
            use_skip_connections=use_skip_connections, dropout=dropout,
        )
    elif model_size == "large":
        return TimeseriesDenoisingModel(
            input_channels=input_channels, output_channels=output_channels,
            hidden_channels=[128, 256, 512, 1024], bottleneck_channels=512,
            use_skip_connections=use_skip_connections, dropout=dropout,
        )
    else:
        raise ValueError(f"Unknown model_size: {model_size}")
