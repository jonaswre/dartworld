from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest
from PIL import Image, ImageDraw


def _jpeg(camera: int, dart_count: int) -> bytes:
    image = Image.new("RGB", (128, 96), (28 + camera * 10, 32, 35))
    draw = ImageDraw.Draw(image)
    draw.ellipse((24, 8, 104, 88), outline=(220, 210, 180), width=3)
    for dart in range(dart_count):
        x = 64 + dart * 7
        draw.line((x, 48, x - 12, 16), fill=(255, 120, 30), width=2)
    output = io.BytesIO()
    image.save(output, "JPEG", quality=90)
    return output.getvalue()


def _setup(setup_id: str) -> dict:
    calibration = {
        "0": [[0.555, 0.846], [0.846, 0.445], [0.445, 0.154], [0.154, 0.555]],
        "1": [[0.575, 0.836], [0.826, 0.425], [0.425, 0.164], [0.174, 0.575]],
        "2": [[0.535, 0.826], [0.866, 0.465], [0.465, 0.174], [0.134, 0.535]],
    }
    distortion = {
        str(camera): {"K": [[100, 0, 64], [0, 100, 48], [0, 0, 1]]} for camera in range(3)
    }
    return {
        "schema_version": 3,
        "session_id": f"session-{setup_id}",
        "setup_id": setup_id,
        "camera_resolution": {"width": 128, "height": 96},
        "config": {"calibration": calibration, "distortion": distortion},
    }


def _sample(sample_id: str, setup_id: str, dart_count: int) -> tuple[dict, dict[str, bytes]]:
    files: dict[str, bytes] = {}
    sequence = []
    for camera in range(3):
        name = f"{sample_id}.cam-{camera}-frame-07.jpg"
        data = _jpeg(camera, dart_count)
        files[name] = data
        sequence.append(
            {
                "camera": camera,
                "file": name,
                "requested_offset_ms": 750,
                "actual_offset_ms": 748 + camera,
                "captured_at": "2026-08-19T12:00:00Z",
                "sha256": hashlib.sha256(data).hexdigest(),
                "role": "stable-after",
                "world_state": "after",
            }
        )
    darts = [
        {
            "id": f"{sample_id}-dart-{index + 1}",
            "order": index + 1,
            "coordinates": {"x": 0.08 + index * 0.12, "y": -0.12 + index * 0.07},
            "segment": {"name": "S20", "number": 20, "multiplier": 1},
        }
        for index in range(dart_count)
    ]
    detections = []
    for index, dart in enumerate(darts):
        detections.append(
            {
                "coords": dart["coordinates"],
                "detections": [
                    {
                        "imageLine": {
                            "x1": 30 + camera * 15,
                            "y1": 12,
                            "x2": 65 + index * 5,
                            "y2": 51,
                        }
                    }
                    for camera in range(3)
                ],
            }
        )
    detection_name = f"{sample_id}.teacher-detections.json"
    detection_data = json.dumps(detections).encode()
    files[detection_name] = detection_data
    setup_name = f"{sample_id}.setup.json"
    files[setup_name] = json.dumps(_setup(setup_id)).encode()
    label = {
        "schema_version": 3,
        "sample_id": sample_id,
        "session_id": f"session-{setup_id}",
        "setup_id": setup_id,
        "setup_file": setup_name,
        "captured_at": "2026-08-19T12:00:00Z",
        "label_source": "autodarts",
        "supervision": "teacher-world-state",
        "capture_reason": "periodic-world-observation",
        "has_coordinates": dart_count > 0,
        "coordinates": darts[-1]["coordinates"] if darts else {"x": 0, "y": 0},
        "segment": darts[-1]["segment"] if darts else {},
        "dart_index": dart_count,
        "dart_count": dart_count,
        "frames": {"before": [], "after": [entry["file"] for entry in sequence]},
        "frame_sequence": sequence,
        "teacher_artifacts": [
            {
                "kind": "detections",
                "file": detection_name,
                "source": "/api/state/detections",
                "media_type": "application/json",
                "sha256": hashlib.sha256(detection_data).hexdigest(),
            }
        ],
        "world_after": {
            "state_id": f"world-{sample_id}",
            "observed_at": "2026-08-19T12:00:00Z",
            "source": "autodarts",
            "confidence": "teacher",
            "darts": darts,
        },
        "review_status": "unreviewed",
    }
    return label, files


def write_snapshot(path: Path, specifications: list[tuple[str, str, int]]) -> Path:
    samples = [_sample(*specification) for specification in specifications]
    frame_count = 0
    artifact_count = 0
    with tarfile.open(path, "w:") as archive:
        for (label, files), (sample_id, _, _) in zip(samples, specifications, strict=True):
            members = {f"{sample_id}.json": json.dumps(label).encode(), **files}
            for name, data in members.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                info.mode = 0o600
                archive.addfile(info, io.BytesIO(data))
            frame_count += len(label["frame_sequence"])
            artifact_count += len(label["teacher_artifacts"])
        manifest = json.dumps(
            {
                "schema_version": 1,
                "complete": True,
                "sample_count": len(specifications),
                "frame_count": frame_count,
                "artifact_count": artifact_count,
                "sample_ids": [sample_id for sample_id, _, _ in specifications],
            }
        ).encode()
        info = tarfile.TarInfo("_autodarts_manifest.json")
        info.size = len(manifest)
        info.mode = 0o600
        archive.addfile(info, io.BytesIO(manifest))
    return path


@pytest.fixture
def snapshot(tmp_path: Path) -> Path:
    return write_snapshot(
        tmp_path / "recorder.tar",
        [("sample-empty", "setup-a", 0), ("sample-two", "setup-b", 2)],
    )
