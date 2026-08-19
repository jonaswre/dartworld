from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class WorldModelConfig:
    image_size: int = 384
    hidden_dim: int = 128
    queries: int = 16
    attention_heads: int = 4
    encoder_layers: int = 2
    decoder_layers: int = 3
    token_grid: int = 12
    dropout: float = 0.1

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


class ConvBlock(nn.Sequential):
    def __init__(self, inputs: int, outputs: int, stride: int = 1) -> None:
        super().__init__(
            nn.Conv2d(inputs, outputs, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(outputs),
            nn.GELU(),
            nn.Conv2d(outputs, outputs, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(outputs),
            nn.GELU(),
        )


def _position_encoding(grid: int, hidden_dim: int) -> torch.Tensor:
    if hidden_dim % 4:
        raise ValueError("hidden_dim must be divisible by four")
    y, x = torch.meshgrid(torch.linspace(0, 1, grid), torch.linspace(0, 1, grid), indexing="ij")
    frequencies = torch.exp(
        torch.arange(hidden_dim // 4, dtype=torch.float32)
        * (-math.log(10_000.0) / max(1, hidden_dim // 4 - 1))
    )
    values = torch.cat(
        (
            torch.sin(x.reshape(-1, 1) / frequencies),
            torch.cos(x.reshape(-1, 1) / frequencies),
            torch.sin(y.reshape(-1, 1) / frequencies),
            torch.cos(y.reshape(-1, 1) / frequencies),
        ),
        dim=1,
    )
    return values[:, :hidden_dim]


class DartworldModel(nn.Module):
    """Shared-view encoder and set decoder for a board-centric physical world."""

    def __init__(self, config: WorldModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or WorldModelConfig()
        hidden = self.config.hidden_dim
        self.encoder = nn.Sequential(
            ConvBlock(3, hidden // 4, stride=2),
            ConvBlock(hidden // 4, hidden // 2, stride=2),
            ConvBlock(hidden // 2, hidden, stride=2),
        )
        self.token_pool = nn.AdaptiveAvgPool2d((self.config.token_grid, self.config.token_grid))
        encoder_layer = nn.TransformerEncoderLayer(
            hidden,
            self.config.attention_heads,
            dim_feedforward=hidden * 4,
            dropout=self.config.dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.fusion = nn.TransformerEncoder(encoder_layer, self.config.encoder_layers)
        decoder_layer = nn.TransformerDecoderLayer(
            hidden,
            self.config.attention_heads,
            dim_feedforward=hidden * 4,
            dropout=self.config.dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, self.config.decoder_layers)
        self.queries = nn.Parameter(torch.randn(self.config.queries, hidden) * 0.02)
        self.presence_head = nn.Linear(hidden, 1)
        self.tip_head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 2))
        self.direction_head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 3)
        )
        self.homography_head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 8)
        )
        self.line_head = nn.Sequential(
            nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Linear(hidden, 4)
        )
        self.register_buffer(
            "spatial_position",
            _position_encoding(self.config.token_grid, hidden),
            persistent=False,
        )

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        if images.ndim != 5 or images.shape[1] != 3 or images.shape[2] != 3:
            raise ValueError("images must have shape [batch, 3 cameras, 3 channels, height, width]")
        batch, views = images.shape[:2]
        features = self.encoder(images.flatten(0, 1))
        tokens = self.token_pool(features).flatten(2).transpose(1, 2)
        tokens = tokens + self.spatial_position.to(dtype=tokens.dtype)
        view_tokens = tokens.mean(dim=1).reshape(batch, views, -1)
        memory = self.fusion(tokens.reshape(batch, views * tokens.shape[1], -1))
        queries = self.queries.unsqueeze(0).expand(batch, -1, -1)
        decoded = self.decoder(queries, memory)

        query_views = decoded.unsqueeze(2).expand(-1, -1, views, -1)
        pooled_views = view_tokens.unsqueeze(1).expand(-1, decoded.shape[1], -1, -1)
        lines = torch.sigmoid(self.line_head(torch.cat((query_views, pooled_views), dim=-1)))
        return {
            "presence_logits": self.presence_head(decoded).squeeze(-1),
            "tips": torch.tanh(self.tip_head(decoded)) * 1.5,
            "directions": F.normalize(self.direction_head(decoded), dim=-1, eps=1e-6),
            "lines": lines,
            "homographies": self.homography_head(view_tokens),
        }


class OnnxWorldModel(nn.Module):
    """Tuple-returning inference wrapper with a stable ONNX contract."""

    def __init__(self, model: DartworldModel) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        output = self.model(images)
        return (
            output["presence_logits"],
            output["tips"],
            output["directions"],
            output["lines"],
            output["homographies"],
        )
