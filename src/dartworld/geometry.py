from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class GeometryTargets:
    directions: np.ndarray
    direction_valid: np.ndarray
    lines: np.ndarray
    line_valid: np.ndarray
    homographies: np.ndarray
    homography_valid: np.ndarray


def _configuration(setup: dict[str, Any] | None) -> dict[str, Any]:
    if not setup:
        return {}
    config = setup.get("config") or {}
    if isinstance(config, str):
        try:
            config = json.loads(config)
        except json.JSONDecodeError:
            return {}
    return config if isinstance(config, dict) else {}


def camera_resolution(setup: dict[str, Any] | None) -> tuple[float, float]:
    config = _configuration(setup)
    resolution = (setup or {}).get("camera_resolution") or {}
    camera = config.get("cam") or {}
    width = float(resolution.get("width") or camera.get("width") or 0)
    height = float(resolution.get("height") or camera.get("height") or 0)
    return width, height


def _calibration_board_points() -> np.ndarray:
    angles = np.deg2rad(np.asarray([9, 99, 189, 279], dtype=np.float64))
    return np.stack((np.sin(angles), np.cos(angles)), axis=1)


def solve_homography(source: np.ndarray, destination: np.ndarray) -> np.ndarray | None:
    rows: list[list[float]] = []
    values: list[float] = []
    for (x, y), (u, v) in zip(source, destination, strict=True):
        rows.extend(([x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]))
        values.extend((u, v))
    try:
        coefficients = np.linalg.solve(np.asarray(rows), np.asarray(values))
    except np.linalg.LinAlgError:
        return None
    return np.asarray(
        [
            [coefficients[0], coefficients[1], coefficients[2]],
            [coefficients[3], coefficients[4], coefficients[5]],
            [coefficients[6], coefficients[7], 1.0],
        ],
        dtype=np.float64,
    )


def camera_homography(setup: dict[str, Any] | None, camera: int) -> np.ndarray | None:
    config = _configuration(setup)
    width, height = camera_resolution(setup)
    if width <= 0 or height <= 0:
        return None
    destination = (config.get("calibration") or {}).get(str(camera)) or []
    if len(destination) < 4:
        destination = ((config.get("dartboard") or {}).get(str(camera)) or {}).get(
            "doubleOuters"
        ) or []
        if len(destination) >= 16:
            destination = [destination[index] for index in (0, 5, 10, 15)]
    if len(destination) < 4:
        return None
    points = np.asarray(destination[:4], dtype=np.float64)
    if points.shape != (4, 2):
        return None
    if np.max(np.abs(points)) <= 2:
        points = points * np.asarray([width, height])
    return solve_homography(_calibration_board_points(), points)


def normalized_homography(setup: dict[str, Any] | None, camera: int) -> np.ndarray | None:
    homography = camera_homography(setup, camera)
    width, height = camera_resolution(setup)
    if homography is None or width <= 0 or height <= 0:
        return None
    normalized = np.diag([1 / width, 1 / height, 1.0]) @ homography
    return normalized.reshape(-1)[:8].astype(np.float32)


def _camera_poses(setup: dict[str, Any] | None) -> dict[int, dict[str, np.ndarray | float]]:
    config = _configuration(setup)
    distortion = config.get("distortion") or {}
    poses: dict[int, dict[str, np.ndarray | float]] = {}
    for camera in range(3):
        homography = camera_homography(setup, camera)
        matrix = (distortion.get(str(camera)) or {}).get("K") or []
        if homography is None:
            continue
        intrinsic = np.asarray(matrix, dtype=np.float64)
        if intrinsic.shape != (3, 3) or intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0:
            continue
        inverse = np.linalg.inv(intrinsic)
        h1, h2, h3 = (inverse @ homography[:, index] for index in range(3))
        scale = 2.0 / (np.linalg.norm(h1) + np.linalg.norm(h2))
        r1 = h1 * scale
        r1 /= np.linalg.norm(r1)
        r2 = h2 * scale
        r2 -= r1 * np.dot(r1, r2)
        r2 /= np.linalg.norm(r2)
        r3 = np.cross(r1, r2)
        r3 /= np.linalg.norm(r3)
        translation = h3 * scale
        center = -np.asarray(
            [np.dot(r1, translation), np.dot(r2, translation), np.dot(r3, translation)]
        )
        poses[camera] = {
            "fx": intrinsic[0, 0],
            "fy": intrinsic[1, 1],
            "cx": intrinsic[0, 2],
            "cy": intrinsic[1, 2],
            "r1": r1,
            "r2": r2,
            "r3": r3,
            "center": center,
        }
    return poses


def _nearest_world_indices(
    detections: list[dict[str, Any]], darts: list[dict[str, Any]]
) -> dict[int, int]:
    remaining = set(range(len(darts)))
    result: dict[int, int] = {}
    for detection_index, detection in enumerate(detections):
        coordinates = detection.get("coords") or {}
        if not remaining or "x" not in coordinates or "y" not in coordinates:
            continue
        best = min(
            remaining,
            key=lambda index: (
                (
                    float((darts[index].get("coordinates") or {}).get("x", 0))
                    - float(coordinates["x"])
                )
                ** 2
                + (
                    float((darts[index].get("coordinates") or {}).get("y", 0))
                    - float(coordinates["y"])
                )
                ** 2
            ),
        )
        remaining.remove(best)
        result[detection_index] = best
    return result


def geometry_targets(
    setup: dict[str, Any] | None,
    darts: list[dict[str, Any]],
    detections: list[dict[str, Any]] | None,
) -> GeometryTargets:
    count = len(darts)
    directions = np.zeros((count, 3), dtype=np.float32)
    direction_valid = np.zeros(count, dtype=np.bool_)
    lines = np.zeros((count, 3, 4), dtype=np.float32)
    line_valid = np.zeros((count, 3), dtype=np.bool_)
    homographies = np.zeros((3, 8), dtype=np.float32)
    homography_valid = np.zeros(3, dtype=np.bool_)
    for camera in range(3):
        value = normalized_homography(setup, camera)
        if value is not None:
            homographies[camera] = value
            homography_valid[camera] = True

    if not detections or not darts:
        return GeometryTargets(
            directions,
            direction_valid,
            lines,
            line_valid,
            homographies,
            homography_valid,
        )

    width, height = camera_resolution(setup)
    poses = _camera_poses(setup)
    matches = _nearest_world_indices(detections, darts)
    if poses:
        front_sign = -1.0 if np.mean([pose["center"][2] for pose in poses.values()]) < 0 else 1.0
    else:
        front_sign = 1.0

    for detection_index, dart_index in matches.items():
        result = detections[detection_index]
        normals: list[np.ndarray] = []
        for camera, detection in enumerate(result.get("detections") or []):
            image_line = (detection or {}).get("imageLine") or {}
            required = ("x1", "y1", "x2", "y2")
            if not all(
                key in image_line and math.isfinite(float(image_line[key])) for key in required
            ):
                continue
            raw = np.asarray([float(image_line[key]) for key in required], dtype=np.float64)
            if width > 0 and height > 0 and camera < 3:
                lines[dart_index, camera] = raw / np.asarray([width, height, width, height])
                line_valid[dart_index, camera] = True
            pose = poses.get(camera)
            if pose is None:
                continue
            p1 = np.asarray([raw[0], raw[1], 1.0])
            p2 = np.asarray([raw[2], raw[3], 1.0])
            pixel_line = np.cross(p1, p2)
            camera_normal = np.asarray(
                [
                    pose["fx"] * pixel_line[0],
                    pose["fy"] * pixel_line[1],
                    pose["cx"] * pixel_line[0] + pose["cy"] * pixel_line[1] + pixel_line[2],
                ]
            )
            world_normal = np.asarray(
                [
                    np.dot(pose["r1"], camera_normal),
                    np.dot(pose["r2"], camera_normal),
                    np.dot(pose["r3"], camera_normal),
                ]
            )
            length = np.linalg.norm(world_normal)
            if length > 0:
                normals.append(world_normal / length)
        if len(normals) < 2:
            continue
        normal_matrix = np.stack(normals)
        _, vectors = np.linalg.eigh(normal_matrix.T @ normal_matrix)
        direction = vectors[:, 0]
        if direction[2] * front_sign < 0:
            direction *= -1
        direction[2] *= front_sign
        direction /= np.linalg.norm(direction)
        directions[dart_index] = direction.astype(np.float32)
        direction_valid[dart_index] = True

    return GeometryTargets(
        directions,
        direction_valid,
        lines,
        line_valid,
        homographies,
        homography_valid,
    )
