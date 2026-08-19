from __future__ import annotations

import hashlib
import io
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset

from .archive import ArchivedSample, RecorderArchive
from .geometry import geometry_targets


@dataclass(frozen=True)
class StateExample:
    sample: ArchivedSample
    state: str
    frame_triplets: tuple[tuple[str, str, str], ...]
    world: dict[str, Any]

    @property
    def key(self) -> str:
        return f"{self.sample.sample_id}:{self.state}"

    @property
    def setup_id(self) -> str:
        return str(self.sample.label.get("setup_id") or "unknown")


def _complete_triplets(label: dict[str, Any], state: str) -> tuple[tuple[str, str, str], ...]:
    groups: dict[int, dict[int, str]] = {}
    for frame in label.get("frame_sequence") or []:
        if not isinstance(frame, dict) or frame.get("world_state") != state:
            continue
        if frame.get("role") not in {"stable-before", "stable-after", "stable-world"}:
            continue
        camera = frame.get("camera")
        offset = frame.get("requested_offset_ms")
        name = frame.get("file")
        if camera in {0, 1, 2} and isinstance(offset, int) and isinstance(name, str):
            groups.setdefault(offset, {})[camera] = name
    triplets = [
        tuple(group[camera] for camera in range(3)) for group in groups.values() if len(group) == 3
    ]
    if triplets:
        return tuple(triplets)

    legacy = (label.get("frames") or {}).get(state) or []
    if len(legacy) >= 3:
        return (tuple(legacy[:3]),)
    return ()


def build_state_examples(archive: RecorderArchive) -> tuple[StateExample, ...]:
    examples: list[StateExample] = []
    for sample in archive.samples:
        for state in ("before", "after"):
            world = sample.label.get(f"world_{state}")
            if not isinstance(world, dict) or not isinstance(world.get("darts"), list):
                continue
            triplets = _complete_triplets(sample.label, state)
            if triplets:
                examples.append(StateExample(sample, state, triplets, world))
    return tuple(examples)


def _seed_for(value: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{value}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


class DartworldDataset(Dataset[dict[str, Any]]):
    """Three-view stable board states with unordered physical-dart targets."""

    def __init__(
        self,
        archive: RecorderArchive,
        examples: tuple[StateExample, ...] | list[StateExample] | None = None,
        *,
        image_size: int = 384,
        training: bool = False,
        seed: int = 17,
    ) -> None:
        self.archive = archive
        self.examples = tuple(examples) if examples is not None else build_state_examples(archive)
        self.image_size = image_size
        self.training = training
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.examples)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _rng(self, example: StateExample) -> random.Random:
        return random.Random(_seed_for(f"{example.key}:{self.epoch}", self.seed))

    def _decode_image(self, name: str, rng: random.Random) -> torch.Tensor:
        with Image.open(io.BytesIO(self.archive.read_bytes(name))) as source:
            image = source.convert("RGB").resize(
                (self.image_size, self.image_size), Image.Resampling.BILINEAR
            )
        if self.training:
            image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.65, 1.35))
            image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.75, 1.3))
            image = ImageEnhance.Color(image).enhance(rng.uniform(0.7, 1.25))
            if rng.random() < 0.15:
                image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.1, 1.2)))
        values = np.asarray(image, dtype=np.float32) / 255.0
        values = (values - np.asarray([0.485, 0.456, 0.406])) / np.asarray([0.229, 0.224, 0.225])
        return torch.from_numpy(values.transpose(2, 0, 1).astype(np.float32))

    def _detections(self, sample: ArchivedSample) -> list[dict[str, Any]] | None:
        for artifact in sample.label.get("teacher_artifacts") or []:
            if isinstance(artifact, dict) and artifact.get("kind") == "detections":
                value = self.archive.read_json(str(artifact.get("file")))
                return value if isinstance(value, list) else None
        return None

    def __getitem__(self, index: int) -> dict[str, Any]:
        example = self.examples[index]
        rng = self._rng(example)
        triplet = (
            rng.choice(example.frame_triplets) if self.training else example.frame_triplets[-1]
        )
        camera_order = [0, 1, 2]
        if self.training:
            rng.shuffle(camera_order)
        images = torch.stack([self._decode_image(triplet[camera], rng) for camera in camera_order])

        darts = example.world.get("darts") or []
        geometry = geometry_targets(
            example.sample.setup,
            darts,
            self._detections(example.sample) if example.state == "after" else None,
        )
        positions = np.asarray(
            [
                [
                    float((dart.get("coordinates") or {}).get("x", 0)),
                    float((dart.get("coordinates") or {}).get("y", 0)),
                ]
                for dart in darts
            ],
            dtype=np.float32,
        ).reshape(-1, 2)
        directions = geometry.directions
        world_darts = np.concatenate((positions, directions), axis=1)

        return {
            "images": images,
            "target": {
                "darts": torch.from_numpy(world_darts),
                "direction_valid": torch.from_numpy(geometry.direction_valid),
                "lines": torch.from_numpy(geometry.lines[:, camera_order]),
                "line_valid": torch.from_numpy(geometry.line_valid[:, camera_order]),
                "homographies": torch.from_numpy(geometry.homographies[camera_order]),
                "homography_valid": torch.from_numpy(geometry.homography_valid[camera_order]),
            },
            "metadata": {
                "key": example.key,
                "sample_id": example.sample.sample_id,
                "setup_id": example.setup_id,
                "state": example.state,
                "frame_files": [triplet[camera] for camera in camera_order],
                "dart_ids": [str(dart.get("id") or "") for dart in darts],
            },
        }


def collate_world_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "images": torch.stack([item["images"] for item in items]),
        "targets": [item["target"] for item in items],
        "metadata": [item["metadata"] for item in items],
    }
