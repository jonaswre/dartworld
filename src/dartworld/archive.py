from __future__ import annotations

import hashlib
import json
import os
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any


class InvalidArchiveError(ValueError):
    """Raised when a recorder snapshot is incomplete or internally inconsistent."""


@dataclass(frozen=True)
class ArchivedSample:
    sample_id: str
    label: dict[str, Any]
    setup: dict[str, Any] | None


def _plain_member_name(name: str) -> bool:
    path = PurePosixPath(name)
    return bool(name) and path.name == name and name not in {".", ".."}


class RecorderArchive:
    """Validated, random-access view of an compatible recorder tar snapshot."""

    manifest_name = "_autodarts_manifest.json"

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self._members: frozenset[str]
        self.manifest: dict[str, Any]
        self.samples: tuple[ArchivedSample, ...]
        self._validate_and_index()

    def _validate_and_index(self) -> None:
        try:
            with tarfile.open(self.path, mode="r:") as archive:
                members = archive.getmembers()
                names = [member.name for member in members]
                if not members or names[-1] != self.manifest_name:
                    raise InvalidArchiveError("completion manifest must be the final tar member")
                if len(names) != len(set(names)):
                    raise InvalidArchiveError("archive contains duplicate member names")
                if any(
                    not member.isfile() or not _plain_member_name(member.name) for member in members
                ):
                    raise InvalidArchiveError(
                        "archive must contain only safe, top-level regular files"
                    )
                self._members = frozenset(names)
                self.manifest = self._read_json_from(archive, self.manifest_name)
                if self.manifest.get("complete") is not True:
                    raise InvalidArchiveError("completion manifest is not marked complete")

                sample_ids = self.manifest.get("sample_ids")
                if not isinstance(sample_ids, list) or any(
                    not isinstance(value, str) or not _plain_member_name(value)
                    for value in sample_ids
                ):
                    raise InvalidArchiveError("manifest sample_ids is invalid")
                if len(sample_ids) != len(set(sample_ids)):
                    raise InvalidArchiveError("manifest contains duplicate sample IDs")
                if self.manifest.get("sample_count") != len(sample_ids):
                    raise InvalidArchiveError("manifest sample count does not match sample_ids")

                samples: list[ArchivedSample] = []
                frame_count = 0
                artifact_count = 0
                for sample_id in sample_ids:
                    label_name = f"{sample_id}.json"
                    if label_name not in self._members:
                        raise InvalidArchiveError(f"sample {sample_id} has no label")
                    label = self._read_json_from(archive, label_name)
                    if label.get("sample_id") != sample_id:
                        raise InvalidArchiveError(f"label identity mismatch for {sample_id}")

                    frame_names = self._frame_names(label)
                    artifact_names = self._artifact_names(label)
                    for member_name in (*frame_names, *artifact_names):
                        if member_name not in self._members:
                            raise InvalidArchiveError(
                                f"sample {sample_id} references missing member {member_name}"
                            )
                    frame_count += len(set(frame_names))
                    artifact_count += len(artifact_names)
                    for frame in label.get("frame_sequence") or []:
                        if isinstance(frame, dict) and frame.get("sha256"):
                            self._verify_hash(
                                archive, str(frame.get("file")), str(frame.get("sha256"))
                            )
                    for artifact in label.get("teacher_artifacts") or []:
                        if isinstance(artifact, dict) and artifact.get("sha256"):
                            self._verify_hash(
                                archive, str(artifact.get("file")), str(artifact.get("sha256"))
                            )

                    setup = None
                    setup_name = label.get("setup_file")
                    if setup_name:
                        if not isinstance(setup_name, str) or setup_name not in self._members:
                            raise InvalidArchiveError(f"sample {sample_id} has no referenced setup")
                        setup = self._read_json_from(archive, setup_name)
                        if label.get("setup_id") and setup.get("setup_id") != label.get("setup_id"):
                            raise InvalidArchiveError(f"setup identity mismatch for {sample_id}")
                    samples.append(ArchivedSample(sample_id, label, setup))

                if self.manifest.get("frame_count") != frame_count:
                    raise InvalidArchiveError("manifest frame count does not match labels")
                if self.manifest.get("artifact_count") != artifact_count:
                    raise InvalidArchiveError("manifest artifact count does not match labels")
                self.samples = tuple(samples)
        except tarfile.TarError as error:
            raise InvalidArchiveError(f"invalid tar archive: {error}") from error

    @staticmethod
    def _read_json_from(archive: tarfile.TarFile, name: str) -> dict[str, Any]:
        member = archive.extractfile(name)
        if member is None:
            raise InvalidArchiveError(f"cannot read {name}")
        try:
            value = json.load(member)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise InvalidArchiveError(f"invalid JSON in {name}") from error
        if not isinstance(value, dict):
            raise InvalidArchiveError(f"JSON member {name} is not an object")
        return value

    @staticmethod
    def _verify_hash(archive: tarfile.TarFile, name: str, expected: str) -> None:
        member = archive.extractfile(name)
        if member is None:
            raise InvalidArchiveError(f"cannot read {name}")
        digest = hashlib.sha256()
        while chunk := member.read(1024 * 1024):
            digest.update(chunk)
        if digest.hexdigest() != expected.lower():
            raise InvalidArchiveError(f"checksum mismatch for {name}")

    @staticmethod
    def _frame_names(label: dict[str, Any]) -> tuple[str, ...]:
        sequence = label.get("frame_sequence") or []
        if sequence:
            values = [frame.get("file") for frame in sequence if isinstance(frame, dict)]
        else:
            frames = label.get("frames") or {}
            values = [*(frames.get("before") or []), *(frames.get("after") or [])]
        if any(not isinstance(value, str) or not _plain_member_name(value) for value in values):
            raise InvalidArchiveError("label contains an unsafe frame name")
        return tuple(values)

    @staticmethod
    def _artifact_names(label: dict[str, Any]) -> tuple[str, ...]:
        values = [
            artifact.get("file")
            for artifact in label.get("teacher_artifacts") or []
            if isinstance(artifact, dict)
        ]
        if any(not isinstance(value, str) or not _plain_member_name(value) for value in values):
            raise InvalidArchiveError("label contains an unsafe teacher artifact name")
        return tuple(values)

    def read_bytes(self, member_name: str) -> bytes:
        if member_name not in self._members:
            raise KeyError(member_name)
        with tarfile.open(self.path, mode="r:") as archive:
            member = archive.extractfile(member_name)
            if member is None:
                raise InvalidArchiveError(f"cannot read {member_name}")
            return member.read()

    def read_json(self, member_name: str) -> Any:
        try:
            return json.loads(self.read_bytes(member_name))
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise InvalidArchiveError(f"invalid JSON in {member_name}") from error


def fetch_snapshot(url: str, destination: str | os.PathLike[str]) -> Path:
    """Download, validate, and atomically publish a recorder snapshot."""

    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".partial", dir=target.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        RecorderArchive(temporary)
        temporary.replace(target)
        return target
    finally:
        temporary.unlink(missing_ok=True)
