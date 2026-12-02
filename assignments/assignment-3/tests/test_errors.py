"""The failure groups, checked on hand-made pixel counts."""

from __future__ import annotations

import pytest

from src.errors import classify


@pytest.mark.parametrize("predicted,on_target,on_distractors,target,group", [
    (0, 0, 0, 100, "empty"),
    (4, 4, 0, 100, "empty"),            # a few pixels on the target is still next to nothing
    (100, 10, 80, 100, "wrong instance"),
    (200, 60, 90, 100, "merged"),
    (60, 50, 0, 200, "partial"),
    (300, 80, 10, 100, "spill"),
    (100, 10, 20, 100, "off target"),
    (100, 30, 40, 100, "off target"),   # more on distractors than on the target, but under half of P
])
def test_every_failure_falls_in_exactly_one_group(predicted, on_target, on_distractors, target, group) -> None:
    assert classify(predicted, on_target, on_distractors, target) == group
