"""Evaluation contract, checked against a synthetic loader rather than a trained run."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data import collate
from src.evaluate import distractor_bin, predict, select_examples, slice_means


class Fixed(nn.Module):
    """Predicts the left half of every frame, so each pair's IoU is known in advance."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))

    def forward(self, images, tokens, attention):
        logits = torch.zeros(images.shape[0], 2, *images.shape[-2:])
        logits[:, 1, :, : images.shape[-1] // 2] = 1.0
        return logits


def samples(count: int = 5, size: int = 4) -> list[dict]:
    rows = []
    for index in range(count):
        mask = torch.zeros(size, size, dtype=torch.long)
        mask[:, : index % (size + 1)] = 1   # 0 to `size` columns of target
        rows.append({"image": torch.randn(3, size, size), "tokens": torch.tensor([101, 7, 102]),
                     "mask": mask, "ref_id": index})
    return rows


def test_predict_scores_every_pair_in_loader_order() -> None:
    loader = DataLoader(samples(), batch_size=2, collate_fn=collate)
    metrics, rows = predict(Fixed(), loader, torch.device("cpu"))
    # The prediction is columns 0 and 1; pair k has columns 0 to k - 1 as its target.
    assert [round(row["iou"], 4) for row in rows] == [0.0, 0.5, 1.0, round(2 / 3, 4), 0.5]
    assert [row["target_area"] for row in rows] == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert all(row["predicted_area"] == 0.5 for row in rows)
    assert metrics.mean_iou() == pytest.approx(sum(row["iou"] for row in rows) / 5)


def test_the_slices_average_iou_within_each_group() -> None:
    rows = [{"iou": 1.0, "k": "a"}, {"iou": 0.0, "k": "a"}, {"iou": 0.6, "k": "b"}]
    slices = slice_means(rows, "k")
    assert slices["a"] == {"miou": 0.5, "precision_at_50": 0.5, "pairs": 2}
    assert slices["b"]["precision_at_50"] == 1.0


@pytest.mark.parametrize("count,expected", [(2, "2"), (5, "5"), (6, "6+"), (22, "6+")])
def test_distractor_counts_are_binned(count: int, expected: str) -> None:
    assert distractor_bin(count) == expected


def test_examples_follow_the_stated_rule_and_never_repeat() -> None:
    rows = [
        {"iou": 0.95, "distractors": 2, "target_area": 0.2},   # 0 the best
        {"iou": 0.90, "distractors": 2, "target_area": 0.2},   # 1
        {"iou": 0.60, "distractors": 9, "target_area": 0.1},   # 2 correct among the most distractors
        {"iou": 0.40, "distractors": 12, "target_area": 0.1},  # 3 too low to be "correct"
        {"iou": 0.00, "distractors": 9, "target_area": 0.02, "predicted_area": 0.1},  # 4 target too small
        {"iou": 0.05, "distractors": 3, "target_area": 0.40, "predicted_area": 0.1},  # 5 few to confuse
        {"iou": 0.02, "distractors": 6, "target_area": 0.30, "predicted_area": 0.2},  # 6 the confident miss
    ]
    chosen = select_examples(rows, per_tier=1)
    assert chosen == [(0, "correct"), (2, "difficult"), (6, "failure")]
    assert len({index for index, _ in select_examples(rows, per_tier=3)}) == len(select_examples(rows, per_tier=3))
