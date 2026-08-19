from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F


@dataclass
class WorldMetrics:
    states: int = 0
    exact_count: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    matched: int = 0
    tip_error_mm_sum: float = 0
    tip_errors_mm: list[float] | None = None
    angle_error_sum: float = 0
    angle_count: int = 0

    def __post_init__(self) -> None:
        if self.tip_errors_mm is None:
            self.tip_errors_mm = []

    def update(
        self,
        output: dict[str, torch.Tensor],
        targets: list[dict[str, torch.Tensor]],
        threshold: float = 0.5,
    ) -> None:
        probabilities = output["presence_logits"].sigmoid().detach().cpu()
        tips = output["tips"].detach().cpu()
        directions = output["directions"].detach().cpu()
        for batch_index, target in enumerate(targets):
            selected = torch.where(probabilities[batch_index] >= threshold)[0]
            expected = target["darts"].cpu()
            self.states += 1
            self.exact_count += int(len(selected) == len(expected))
            if not len(selected) or not len(expected):
                self.false_positives += len(selected)
                self.false_negatives += len(expected)
                continue
            costs = torch.cdist(tips[batch_index, selected], expected[:, :2], p=2)
            predicted_indices, target_indices = linear_sum_assignment(costs.numpy())
            match_count = min(len(selected), len(expected))
            self.matched += match_count
            self.false_positives += max(0, len(selected) - len(expected))
            self.false_negatives += max(0, len(expected) - len(selected))
            for prediction, truth in zip(predicted_indices, target_indices, strict=True):
                error = float(costs[prediction, truth]) * 170.0
                self.tip_error_mm_sum += error
                self.tip_errors_mm.append(error)
                if bool(target["direction_valid"][truth]):
                    cosine = F.cosine_similarity(
                        directions[batch_index, selected[prediction]].unsqueeze(0),
                        expected[truth, 2:].unsqueeze(0),
                    ).clamp(-1, 1)
                    self.angle_error_sum += float(torch.rad2deg(torch.acos(cosine)))
                    self.angle_count += 1

    def summary(self) -> dict[str, float | int]:
        errors = np.asarray(self.tip_errors_mm or [])

        def error_statistic(function) -> float:
            return float(function(errors)) if len(errors) else 0.0

        return {
            "states": self.states,
            "exact_count_accuracy": self.exact_count / max(1, self.states),
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "matched_darts": self.matched,
            "mean_tip_error_mm": self.tip_error_mm_sum / max(1, self.matched),
            "median_tip_error_mm": error_statistic(np.median),
            "p95_tip_error_mm": error_statistic(lambda values: np.percentile(values, 95)),
            "within_2mm": error_statistic(lambda values: np.mean(values <= 2)),
            "within_5mm": error_statistic(lambda values: np.mean(values <= 5)),
            "within_10mm": error_statistic(lambda values: np.mean(values <= 10)),
            "mean_angle_error_degrees": self.angle_error_sum / max(1, self.angle_count),
        }
