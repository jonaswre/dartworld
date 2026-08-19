from __future__ import annotations

from pathlib import Path

import torch

from .model import OnnxWorldModel
from .training import load_checkpoint


def export_onnx(checkpoint_path: str | Path, output_path: str | Path) -> Path:
    model, checkpoint = load_checkpoint(checkpoint_path)
    model.eval()
    config = model.config
    example = torch.zeros(1, 3, 3, config.image_size, config.image_size)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        OnnxWorldModel(model),
        (example,),
        destination,
        input_names=["images"],
        output_names=["presence_logits", "tips", "directions", "lines", "homographies"],
        dynamic_shapes={"images": {0: "batch"}},
        dynamo=True,
        opset_version=18,
    )
    metadata = destination.with_suffix(destination.suffix + ".json")
    metadata.write_text(
        __import__("json").dumps(
            {
                "schema_version": 1,
                "input": {
                    "name": "images",
                    "shape": ["batch", 3, 3, config.image_size, config.image_size],
                    "normalization": "ImageNet mean/std",
                },
                "outputs": {
                    "presence_logits": ["batch", config.queries],
                    "tips": ["batch", config.queries, 2],
                    "directions": ["batch", config.queries, 3],
                    "lines": ["batch", config.queries, 3, 4],
                    "homographies": ["batch", 3, 8],
                },
                "model_config": checkpoint["model_config"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return destination
