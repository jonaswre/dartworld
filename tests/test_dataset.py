from __future__ import annotations

import torch

from dartworld.archive import RecorderArchive
from dartworld.dataset import DartworldDataset, build_state_examples
from dartworld.splits import create_split_manifest


def test_user_gets_three_views_and_complete_world_targets(snapshot) -> None:
    archive = RecorderArchive(snapshot)
    examples = build_state_examples(archive)
    dataset = DartworldDataset(archive, examples, image_size=64)

    empty = dataset[0]
    populated = dataset[1]

    assert empty["images"].shape == (3, 3, 64, 64)
    assert empty["target"]["darts"].shape == (0, 5)
    assert populated["target"]["darts"].shape == (2, 5)
    assert populated["target"]["direction_valid"].all()
    assert populated["target"]["line_valid"].all()
    assert populated["target"]["homography_valid"].all()
    torch.testing.assert_close(
        populated["target"]["darts"][:, :2],
        torch.tensor([[0.08, -0.12], [0.20, -0.05]]),
    )


def test_setup_split_never_leaks_a_setup_between_partitions(snapshot) -> None:
    archive = RecorderArchive(snapshot)
    examples = build_state_examples(archive)
    split = create_split_manifest(examples, seed=42)

    partitions = {
        name: {example.setup_id for example in split.split(examples, name)}
        for name in ("train", "validation", "test")
    }

    assert partitions["train"]
    assert partitions["validation"]
    assert partitions["train"].isdisjoint(partitions["validation"])
    assert partitions["train"].isdisjoint(partitions["test"])
    assert partitions["validation"].isdisjoint(partitions["test"])
