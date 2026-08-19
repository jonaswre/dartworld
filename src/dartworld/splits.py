from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .dataset import StateExample


@dataclass(frozen=True)
class SplitManifest:
    seed: int
    assignments: dict[str, str]

    def split(self, examples: tuple[StateExample, ...], name: str) -> tuple[StateExample, ...]:
        return tuple(
            example for example in examples if self.assignments.get(example.setup_id) == name
        )

    def counts(self, examples: tuple[StateExample, ...]) -> dict[str, int]:
        return dict(
            Counter(self.assignments.get(example.setup_id, "excluded") for example in examples)
        )

    def write(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                {"schema_version": 1, "seed": self.seed, "assignments": self.assignments},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    @classmethod
    def read(cls, path: str | Path) -> SplitManifest:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        if value.get("schema_version") != 1 or not isinstance(value.get("assignments"), dict):
            raise ValueError("unsupported split manifest")
        return cls(
            int(value.get("seed", 0)),
            {str(k): str(v) for k, v in value["assignments"].items()},
        )


def create_split_manifest(examples: tuple[StateExample, ...], seed: int = 17) -> SplitManifest:
    setup_ids = sorted({example.setup_id for example in examples})
    random.Random(seed).shuffle(setup_ids)
    count = len(setup_ids)
    if count == 0:
        return SplitManifest(seed, {})
    if count == 1:
        return SplitManifest(seed, {setup_ids[0]: "train"})

    test_count = max(1, round(count * 0.15)) if count >= 3 else 0
    validation_count = max(1, round(count * 0.15))
    while test_count + validation_count >= count:
        if test_count:
            test_count -= 1
        elif validation_count > 1:
            validation_count -= 1
        else:
            break
    assignments: dict[str, str] = {}
    for index, setup_id in enumerate(setup_ids):
        if index < test_count:
            split = "test"
        elif index < test_count + validation_count:
            split = "validation"
        else:
            split = "train"
        assignments[setup_id] = split
    return SplitManifest(seed, assignments)
