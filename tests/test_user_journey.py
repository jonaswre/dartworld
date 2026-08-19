from __future__ import annotations

import contextlib
import io
import json

import onnx

from dartworld.archive import RecorderArchive
from dartworld.cli import main
from dartworld.dataset import DartworldDataset, build_state_examples
from dartworld.export import export_onnx
from dartworld.model import WorldModelConfig
from dartworld.splits import SplitManifest
from dartworld.training import TrainConfig, evaluate_model, load_checkpoint, train


def test_user_validates_trains_and_evaluates_recorder_snapshot(snapshot, tmp_path, capsys) -> None:
    assert main(["inspect", str(snapshot)]) == 0
    inspection = json.loads(capsys.readouterr().out)
    assert inspection == {
        "samples": 2,
        "world_states": 2,
        "setups": 2,
        "empty_states": 1,
        "maximum_darts": 2,
    }

    checkpoint_path = tmp_path / "world.pt"
    split = SplitManifest(17, {"setup-a": "train", "setup-b": "train"})
    train(
        snapshot,
        checkpoint_path,
        model_config=WorldModelConfig(
            image_size=32,
            hidden_dim=32,
            queries=4,
            encoder_layers=1,
            decoder_layers=1,
            token_grid=2,
            dropout=0,
        ),
        train_config=TrainConfig(epochs=1, batch_size=2, workers=0, device="cpu"),
        split_manifest=split,
    )
    model, saved = load_checkpoint(checkpoint_path)
    archive = RecorderArchive(snapshot)
    dataset = DartworldDataset(
        archive, build_state_examples(archive), image_size=32, training=False
    )
    metrics = evaluate_model(model, dataset, batch_size=2, workers=0, device="cpu")

    assert checkpoint_path.is_file()
    assert saved["schema_version"] == 1
    assert metrics["states"] == 2
    assert 0 <= metrics["exact_count_accuracy"] <= 1

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        onnx_path = export_onnx(checkpoint_path, tmp_path / "world.onnx")
    exported = onnx.load(onnx_path)
    onnx.checker.check_model(exported)
    contract = json.loads((tmp_path / "world.onnx.json").read_text(encoding="utf-8"))
    assert contract["input"]["shape"] == ["batch", 3, 3, 32, 32]
    assert contract["outputs"]["tips"] == ["batch", 4, 2]
