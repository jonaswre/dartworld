from __future__ import annotations

import argparse
import json
from pathlib import Path

from .archive import RecorderArchive, fetch_snapshot
from .dataset import DartworldDataset, build_state_examples
from .export import export_onnx
from .model import WorldModelConfig
from .splits import SplitManifest, create_split_manifest
from .training import TrainConfig, evaluate_model, load_checkpoint, train


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dartworld")
    commands = parser.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser("fetch", help="download and validate a recorder snapshot")
    fetch.add_argument("url")
    fetch.add_argument("output", type=Path)

    inspect = commands.add_parser("inspect", help="validate and summarize a snapshot")
    inspect.add_argument("archive", type=Path)

    split = commands.add_parser("split", help="write deterministic setup-level splits")
    split.add_argument("archive", type=Path)
    split.add_argument("output", type=Path)
    split.add_argument("--seed", type=int, default=17)

    training = commands.add_parser("train", help="train the three-view world model")
    training.add_argument("archive", type=Path)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--splits", type=Path)
    training.add_argument("--epochs", type=int, default=20)
    training.add_argument("--batch-size", type=int, default=8)
    training.add_argument("--workers", type=int, default=2)
    training.add_argument("--device", default="auto")
    training.add_argument("--image-size", type=int, default=384)
    training.add_argument("--hidden-dim", type=int, default=128)
    training.add_argument("--queries", type=int, default=16)
    training.add_argument("--seed", type=int, default=17)

    evaluation = commands.add_parser("evaluate", help="evaluate a checkpoint by setup split")
    evaluation.add_argument("archive", type=Path)
    evaluation.add_argument("checkpoint", type=Path)
    evaluation.add_argument("--split", choices=("train", "validation", "test"), default="test")
    evaluation.add_argument("--batch-size", type=int, default=8)
    evaluation.add_argument("--workers", type=int, default=2)
    evaluation.add_argument("--device", default="auto")

    export = commands.add_parser("export-onnx", help="export a trained checkpoint for Go inference")
    export.add_argument("checkpoint", type=Path)
    export.add_argument("output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    if arguments.command == "fetch":
        print(fetch_snapshot(arguments.url, arguments.output))
        return 0

    if arguments.command == "inspect":
        archive = RecorderArchive(arguments.archive)
        examples = build_state_examples(archive)
        setups = {example.setup_id for example in examples}
        print(
            json.dumps(
                {
                    "samples": len(archive.samples),
                    "world_states": len(examples),
                    "setups": len(setups),
                    "empty_states": sum(not example.world.get("darts") for example in examples),
                    "maximum_darts": max(
                        (len(example.world.get("darts") or []) for example in examples),
                        default=0,
                    ),
                },
                indent=2,
            )
        )
        return 0

    if arguments.command == "split":
        archive = RecorderArchive(arguments.archive)
        examples = build_state_examples(archive)
        manifest = create_split_manifest(examples, arguments.seed)
        manifest.write(arguments.output)
        print(
            json.dumps(
                {"setups": manifest.assignments, "states": manifest.counts(examples)}, indent=2
            )
        )
        return 0

    if arguments.command == "train":
        split_manifest = SplitManifest.read(arguments.splits) if arguments.splits else None
        train(
            arguments.archive,
            arguments.output,
            model_config=WorldModelConfig(
                image_size=arguments.image_size,
                hidden_dim=arguments.hidden_dim,
                queries=arguments.queries,
            ),
            train_config=TrainConfig(
                epochs=arguments.epochs,
                batch_size=arguments.batch_size,
                workers=arguments.workers,
                seed=arguments.seed,
                device=arguments.device,
            ),
            split_manifest=split_manifest,
        )
        return 0

    if arguments.command == "evaluate":
        model, checkpoint = load_checkpoint(arguments.checkpoint)
        archive = RecorderArchive(arguments.archive)
        examples = build_state_examples(archive)
        split = SplitManifest(
            int(checkpoint["split_manifest"]["seed"]),
            checkpoint["split_manifest"]["assignments"],
        )
        selected = split.split(examples, arguments.split)
        if not selected:
            raise SystemExit(f"split {arguments.split!r} contains no states")
        dataset = DartworldDataset(
            archive, selected, image_size=model.config.image_size, training=False
        )
        print(
            json.dumps(
                evaluate_model(
                    model,
                    dataset,
                    batch_size=arguments.batch_size,
                    workers=arguments.workers,
                    device=arguments.device,
                ),
                indent=2,
            )
        )
        return 0

    if arguments.command == "export-onnx":
        print(export_onnx(arguments.checkpoint, arguments.output))
        return 0
    raise AssertionError(arguments.command)


if __name__ == "__main__":
    raise SystemExit(main())
