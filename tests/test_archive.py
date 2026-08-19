from __future__ import annotations

import io
import tarfile

import pytest

from dartworld.archive import InvalidArchiveError, RecorderArchive


def test_accepts_complete_recorder_snapshot(snapshot) -> None:
    archive = RecorderArchive(snapshot)

    assert archive.manifest["complete"] is True
    assert [sample.sample_id for sample in archive.samples] == ["sample-empty", "sample-two"]
    assert archive.samples[1].setup["setup_id"] == "setup-b"


def test_rejects_snapshot_without_final_completion_manifest(tmp_path) -> None:
    path = tmp_path / "incomplete.tar"
    with tarfile.open(path, "w:") as archive:
        data = b"{}"
        info = tarfile.TarInfo("sample.json")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))

    with pytest.raises(InvalidArchiveError, match="completion manifest"):
        RecorderArchive(path)


def test_rejects_frame_changed_after_recorder_export(snapshot) -> None:
    with tarfile.open(snapshot, "r:") as archive:
        member = archive.getmember("sample-empty.cam-0-frame-07.jpg")
        offset = member.offset_data
    with snapshot.open("r+b") as stream:
        stream.seek(offset)
        original = stream.read(1)
        stream.seek(offset)
        stream.write(bytes([original[0] ^ 0x01]))

    with pytest.raises(InvalidArchiveError, match="checksum mismatch"):
        RecorderArchive(snapshot)
