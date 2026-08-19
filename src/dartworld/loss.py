from __future__ import annotations

import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F


def match_queries(
    output: dict[str, torch.Tensor], targets: list[dict[str, torch.Tensor]]
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    matches: list[tuple[torch.Tensor, torch.Tensor]] = []
    probabilities = output["presence_logits"].sigmoid().detach().cpu()
    tips = output["tips"].detach().cpu()
    for batch_index, target in enumerate(targets):
        target_tips = target["darts"][:, :2].detach().cpu()
        if target_tips.shape[0] == 0:
            empty = torch.empty(0, dtype=torch.long)
            matches.append((empty, empty))
            continue
        tip_cost = torch.cdist(tips[batch_index], target_tips, p=1)
        presence_cost = -probabilities[batch_index].unsqueeze(1).expand_as(tip_cost)
        rows, columns = linear_sum_assignment((4.0 * tip_cost + presence_cost).numpy())
        matches.append((torch.as_tensor(rows), torch.as_tensor(columns)))
    return matches


class WorldSetLoss(nn.Module):
    def __init__(
        self,
        *,
        tip_weight: float = 8.0,
        direction_weight: float = 2.0,
        line_weight: float = 1.0,
        homography_weight: float = 1.0,
        presence_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.weights = {
            "tip": tip_weight,
            "direction": direction_weight,
            "line": line_weight,
            "homography": homography_weight,
            "presence": presence_weight,
        }

    def forward(
        self, output: dict[str, torch.Tensor], targets: list[dict[str, torch.Tensor]]
    ) -> dict[str, torch.Tensor]:
        device = output["presence_logits"].device
        matches = match_queries(output, targets)
        presence_target = torch.zeros_like(output["presence_logits"])
        tip_losses: list[torch.Tensor] = []
        direction_losses: list[torch.Tensor] = []
        line_losses: list[torch.Tensor] = []
        homography_losses: list[torch.Tensor] = []

        for batch_index, ((query_indices, target_indices), target) in enumerate(
            zip(matches, targets, strict=True)
        ):
            query_indices = query_indices.to(device)
            target_indices = target_indices.to(device)
            moved = {key: value.to(device) for key, value in target.items()}
            presence_target[batch_index, query_indices] = 1
            if len(query_indices):
                tip_losses.append(
                    F.smooth_l1_loss(
                        output["tips"][batch_index, query_indices],
                        moved["darts"][target_indices, :2],
                    )
                )
                valid_direction = moved["direction_valid"][target_indices]
                if valid_direction.any():
                    predicted = output["directions"][batch_index, query_indices][valid_direction]
                    expected = moved["darts"][target_indices, 2:][valid_direction]
                    direction_losses.append((1 - F.cosine_similarity(predicted, expected)).mean())
                valid_lines = moved["line_valid"][target_indices]
                if valid_lines.any():
                    predicted_lines = output["lines"][batch_index, query_indices]
                    expected_lines = moved["lines"][target_indices]
                    line_losses.append(
                        F.smooth_l1_loss(predicted_lines[valid_lines], expected_lines[valid_lines])
                    )
            valid_pose = moved["homography_valid"]
            if valid_pose.any():
                homography_losses.append(
                    F.smooth_l1_loss(
                        output["homographies"][batch_index][valid_pose],
                        moved["homographies"][valid_pose],
                    )
                )

        def average(values: list[torch.Tensor]) -> torch.Tensor:
            return torch.stack(values).mean() if values else output["presence_logits"].sum() * 0

        positive = max(1, int(presence_target.sum().item()))
        presence_loss = (
            F.binary_cross_entropy_with_logits(
                output["presence_logits"], presence_target, reduction="sum"
            )
            / positive
        )
        losses = {
            "presence": presence_loss,
            "tip": average(tip_losses),
            "direction": average(direction_losses),
            "line": average(line_losses),
            "homography": average(homography_losses),
        }
        losses["total"] = sum(self.weights[name] * value for name, value in losses.items())
        return losses
