from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from .archive import RecorderArchive
from .dataset import DartworldDataset, build_state_examples, collate_world_batch
from .loss import WorldSetLoss
from .metrics import WorldMetrics
from .model import DartworldModel, WorldModelConfig
from .splits import SplitManifest, create_split_manifest


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 20
    batch_size: int = 8
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    workers: int = 2
    seed: int = 17
    device: str = "auto"


def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _loader(
    dataset: DartworldDataset, batch_size: int, workers: int, shuffle: bool
) -> DataLoader[dict[str, Any]]:
    generator = torch.Generator().manual_seed(dataset.seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        collate_fn=collate_world_batch,
        generator=generator,
        persistent_workers=workers > 0,
    )


@torch.no_grad()
def evaluate_model(
    model: DartworldModel,
    dataset: DartworldDataset,
    *,
    batch_size: int = 8,
    workers: int = 2,
    device: str | torch.device = "auto",
) -> dict[str, float | int]:
    resolved = resolve_device(device) if isinstance(device, str) else device
    model.to(resolved).eval()
    metrics = WorldMetrics()
    for batch in _loader(dataset, batch_size, workers, shuffle=False):
        output = model(batch["images"].to(resolved))
        metrics.update(output, batch["targets"])
    return metrics.summary()


def train(
    archive_path: str | Path,
    output_path: str | Path,
    *,
    model_config: WorldModelConfig | None = None,
    train_config: TrainConfig | None = None,
    split_manifest: SplitManifest | None = None,
) -> dict[str, Any]:
    model_config = model_config or WorldModelConfig()
    train_config = train_config or TrainConfig()
    torch.manual_seed(train_config.seed)
    archive = RecorderArchive(archive_path)
    examples = build_state_examples(archive)
    split_manifest = split_manifest or create_split_manifest(examples, train_config.seed)
    train_examples = split_manifest.split(examples, "train")
    validation_examples = split_manifest.split(examples, "validation")
    if not train_examples:
        raise ValueError("the setup split contains no training states")

    train_dataset = DartworldDataset(
        archive,
        train_examples,
        image_size=model_config.image_size,
        training=True,
        seed=train_config.seed,
    )
    validation_dataset = DartworldDataset(
        archive,
        validation_examples,
        image_size=model_config.image_size,
        training=False,
        seed=train_config.seed,
    )
    device = resolve_device(train_config.device)
    model = DartworldModel(model_config).to(device)
    criterion = WorldSetLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_config.learning_rate, weight_decay=train_config.weight_decay
    )
    history: list[dict[str, Any]] = []
    for epoch in range(train_config.epochs):
        train_dataset.set_epoch(epoch)
        loader = _loader(train_dataset, train_config.batch_size, train_config.workers, shuffle=True)
        model.train()
        totals: dict[str, float] = {}
        batches = 0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            output = model(batch["images"].to(device))
            losses = criterion(output, batch["targets"])
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            batches += 1
            for name, value in losses.items():
                totals[name] = totals.get(name, 0.0) + float(value.detach())
        epoch_result: dict[str, Any] = {
            "epoch": epoch + 1,
            "train": {name: value / max(1, batches) for name, value in totals.items()},
        }
        if validation_examples:
            epoch_result["validation"] = evaluate_model(
                model,
                validation_dataset,
                batch_size=train_config.batch_size,
                workers=train_config.workers,
                device=device,
            )
        history.append(epoch_result)
        print(json.dumps(epoch_result, sort_keys=True), flush=True)

    checkpoint = {
        "schema_version": 1,
        "model_config": model_config.to_dict(),
        "train_config": train_config.__dict__,
        "model_state": model.cpu().state_dict(),
        "split_manifest": {
            "seed": split_manifest.seed,
            "assignments": split_manifest.assignments,
        },
        "history": history,
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, destination)
    return checkpoint


def load_checkpoint(path: str | Path) -> tuple[DartworldModel, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("schema_version") != 1:
        raise ValueError("unsupported checkpoint schema")
    model = DartworldModel(WorldModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state"])
    return model, checkpoint
