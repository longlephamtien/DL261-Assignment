"""The support and conflict cases, checked on hand-made scores."""

from __future__ import annotations

import pytest

from src.interaction import align, classify, names_a_side, select_cases, tally


@pytest.mark.parametrize("image,text,fusion,case", [
    (0.1, 0.2, 0.8, "support"),
    (0.7, 0.1, 0.9, "agreement"),
    (0.1, 0.6, 0.5, "agreement"),
    (0.8, 0.1, 0.2, "image conflict"),
    (0.8, 0.7, 0.2, "image conflict"),
    (0.1, 0.6, 0.3, "text conflict"),
    (0.1, 0.1, 0.1, "unresolved"),
])
def test_every_pair_falls_in_exactly_one_case(image, text, fusion, case) -> None:
    assert classify(image, text, fusion) == case


def test_side_words_are_found_through_punctuation_and_case() -> None:
    assert names_a_side("Man on the LEFT.")
    assert names_a_side("far right, blue")
    assert not names_a_side("lefty in a red shirt")
    assert not names_a_side("top bowl")


def row(ref_id: int, iou: float, sentence: str = "man") -> dict:
    return {"ref_id": ref_id, "sentence": sentence, "category": "person", "distractors": 3,
            "distractor_bin": "3", "target_area": 0.1, "iou": iou}


def test_runs_scored_in_different_orders_are_refused() -> None:
    with pytest.raises(ValueError, match="another order"):
        align({"a": [row(1, 0.1), row(2, 0.2)], "b": [row(2, 0.2), row(1, 0.1)]})


def test_the_clearest_cases_are_chosen_by_margin() -> None:
    tables = {
        "image": [row(i, v) for i, v in enumerate([0.1, 0.2, 0.9, 0.6, 0.0])],
        "text": [row(i, v) for i, v in enumerate([0.1, 0.4, 0.1, 0.1, 0.0])],
        "fusion": [row(i, v) for i, v in enumerate([0.9, 0.6, 0.1, 0.4, 0.0])],
    }
    rows = align(tables)
    summary = tally(rows, "image", "text", "fusion")
    assert summary["overall"]["support"]["pairs"] == 2
    assert summary["overall"]["image conflict"]["pairs"] == 2
    assert select_cases(rows, "image", "text", "fusion", count=1) == [(0, "support"), (2, "image conflict")]
