from __future__ import annotations

import torch

from dartworld.loss import WorldSetLoss
from dartworld.model import DartworldModel, WorldModelConfig


def test_model_predicts_an_unordered_world_and_backpropagates() -> None:
    config = WorldModelConfig(
        image_size=32,
        hidden_dim=32,
        queries=4,
        encoder_layers=1,
        decoder_layers=1,
        token_grid=2,
        dropout=0,
    )
    model = DartworldModel(config)
    output = model(torch.randn(2, 3, 3, 32, 32))
    targets = [
        {
            "darts": torch.tensor([[0.1, -0.2, 0.1, 0.2, 0.97]]),
            "direction_valid": torch.tensor([True]),
            "lines": torch.full((1, 3, 4), 0.5),
            "line_valid": torch.ones(1, 3, dtype=torch.bool),
            "homographies": torch.zeros(3, 8),
            "homography_valid": torch.ones(3, dtype=torch.bool),
        },
        {
            "darts": torch.empty(0, 5),
            "direction_valid": torch.empty(0, dtype=torch.bool),
            "lines": torch.empty(0, 3, 4),
            "line_valid": torch.empty(0, 3, dtype=torch.bool),
            "homographies": torch.zeros(3, 8),
            "homography_valid": torch.ones(3, dtype=torch.bool),
        },
    ]

    assert output["presence_logits"].shape == (2, 4)
    assert output["tips"].shape == (2, 4, 2)
    assert output["directions"].shape == (2, 4, 3)
    assert output["lines"].shape == (2, 4, 3, 4)
    assert output["homographies"].shape == (2, 3, 8)
    loss = WorldSetLoss()(output, targets)
    loss["total"].backward()
    assert torch.isfinite(loss["total"])
    assert any(parameter.grad is not None for parameter in model.parameters())
