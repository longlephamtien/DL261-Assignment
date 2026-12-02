"""Where the two modalities support each other and where they conflict. Implemented by #109.

    python -m src.interaction <image-only run> <text-only run> <fusion run> [<fusion run> ...] [--split testB]

Reads each run's `pairs.json` for the split, aligned pair by pair, and calls a pair resolved when
its IoU reaches 0.5, the precision threshold of the evaluation. Against the first fusion run,
every pair falls in one of five cases:

    support        neither unimodal model resolves it and the fusion does: the modalities
                   carried evidence that neither carried alone
    agreement      a unimodal model resolves it and so does the fusion
    image conflict the image-only model resolves it and the fusion does not: the fusion
                   followed the text away from what the image alone got right
    text conflict  only the text-only model resolves it: the fusion followed the image away
                   from what the text alone got right
    unresolved     nobody resolves it

Writes `results/figures/interaction/<split>/`: `interaction.json` with the counts, overall and by
same-category instance count, the fusion gain on expressions with and without a side word,
and overlays of the three clearest support and conflict cases, chosen by rule.
"""

from __future__ import annotations

import argparse
import collections
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from shared import io as shared_io
from shared.device import select_device
from shared.figures import save

from .data import IMAGENET_MEAN, IMAGENET_STD, MIRRORED, build_dataloaders, collate
from .evaluate import DISTRACTOR_BINS, _tint, load_checkpoint
from .figures import FIGURES, SPLITS, configuration
from .utils import evaluation_dir, resolve_path, run_dir as resolve_run

THRESHOLD = 0.5
PREDICTION = (0.08, 0.53, 0.85)
CASES = ("support", "agreement", "image conflict", "text conflict", "unresolved")
SIDE_WORDS = frozenset(MIRRORED)
"""left, right, leftmost, rightmost: the words the EDA counts, in 46.3% of expressions, and the ones
the flip augmentation rewrites."""


def classify(image: float, text: float, fusion: float, threshold: float = THRESHOLD) -> str:
    """The case of one pair, from the three models' IoU on it."""
    by_image, by_text, by_fusion = image >= threshold, text >= threshold, fusion >= threshold
    if by_fusion:
        return "agreement" if by_image or by_text else "support"
    if by_image:
        return "image conflict"
    return "text conflict" if by_text else "unresolved"


def names_a_side(sentence: str) -> bool:
    return any(word.strip(".,") in SIDE_WORDS for word in sentence.lower().split())


def align(tables: dict[str, list[dict]]) -> list[dict]:
    """Rows of every run side by side. The loaders are unshuffled, so the orders must agree."""
    names = list(tables)
    first = tables[names[0]]
    for name in names[1:]:
        if [(r["ref_id"], r["sentence"]) for r in tables[name]] != [(r["ref_id"], r["sentence"]) for r in first]:
            raise ValueError(f"{name} scored its pairs in another order than {names[0]}")
    return [{**{key: row[key] for key in ("ref_id", "sentence", "category", "distractors", "target_area")},
             "distractor_bin": row["distractor_bin"],
             "iou": {name: tables[name][index]["iou"] for name in names}}
            for index, row in enumerate(first)]


def tally(rows: list[dict], image: str, text: str, fusion: str) -> dict:
    """Case counts and shares, overall and per distractor bin; the gain on spatial expressions."""
    for row in rows:
        row["case"] = classify(row["iou"][image], row["iou"][text], row["iou"][fusion])

    def shares(subset: list[dict]) -> dict:
        counts = collections.Counter(row["case"] for row in subset)
        return {case: {"pairs": counts[case], "share": counts[case] / len(subset)} for case in CASES}

    def gain(subset: list[dict]) -> dict:
        if not subset:
            return {"pairs": 0}
        mean = lambda name: sum(row["iou"][name] for row in subset) / len(subset)  # noqa: E731
        return {"pairs": len(subset), "fusion_miou": mean(fusion), "image_miou": mean(image),
                "text_miou": mean(text), "gain_over_image": mean(fusion) - mean(image)}

    side = [row for row in rows if names_a_side(row["sentence"])]
    other = [row for row in rows if not names_a_side(row["sentence"])]
    return {
        "threshold": THRESHOLD,
        "models": {"image": image, "text": text, "fusion": fusion},
        "overall": shares(rows),
        "by_distractors": {b: shares([r for r in rows if r["distractor_bin"] == b])
                           for b in DISTRACTOR_BINS if any(r["distractor_bin"] == b for r in rows)},
        "side_expressions": gain(side),
        "other_expressions": gain(other),
    }


def select_cases(rows: list[dict], image: str, text: str, fusion: str, count: int = 3) -> list[tuple[int, str]]:
    """The clearest cases, by rule.

    support   the largest margin of the fusion over the better unimodal model
    conflict  the largest margin of a unimodal model over the fusion, image and text conflicts
              pooled
    One pair per object; ties fall to loader order.
    """
    order = range(len(rows))
    best_single = lambda i: max(rows[i]["iou"][image], rows[i]["iou"][text])  # noqa: E731
    support = sorted((i for i in order if rows[i]["case"] == "support"),
                     key=lambda i: -(rows[i]["iou"][fusion] - best_single(i)))
    conflict = sorted((i for i in order if rows[i]["case"].endswith("conflict")),
                      key=lambda i: -(best_single(i) - rows[i]["iou"][fusion]))
    return ([(i, "support") for i in distinct(rows, support, count)]
            + [(i, rows[i]["case"]) for i in distinct(rows, conflict, count)])


def distinct(rows: list[dict], ranked: list[int], count: int) -> list[int]:
    """The first `count` of `ranked` with one pair per object: an object can carry the same
    expression twice, which would show one case as two."""
    seen: set[int] = set()
    kept = []
    for index in ranked:
        if rows[index]["ref_id"] not in seen:
            seen.add(rows[index]["ref_id"])
            kept.append(index)
        if len(kept) == count:
            break
    return kept


def plot_cases(rows: list[dict], chosen: list[tuple[int, str]], models: dict, dataset, path: Path) -> None:
    """One row per case: the target in green, then each model's prediction in blue with its IoU.

    One colour for every prediction, so a column is read by its title and never mistaken for the
    ground truth. The caption belongs to the report, not to the figure.
    """
    device = select_device()
    names = list(models)
    fig, axes = plt.subplots(len(chosen), len(names) + 1, figsize=(2.6 * (len(names) + 1), 2.75 * len(chosen)),
                             squeeze=False)
    for line, (index, case) in enumerate(chosen):
        sample = dataset[index]
        batch = collate([sample])
        picture = (sample["image"] * IMAGENET_STD + IMAGENET_MEAN).permute(1, 2, 0).clamp(0, 1).numpy()
        row = rows[index]
        axes[line, 0].imshow(picture)
        axes[line, 0].imshow(_tint(sample["mask"].numpy() == 1, (0.18, 0.49, 0.2), 0.6))
        axes[line, 0].set_title(f"{case}\n\"{row['sentence']}\"", fontsize=8)
        for column, name in enumerate(names, start=1):
            with torch.no_grad():
                logits = models[name](*(batch[key].to(device) for key in ("images", "tokens", "attention")))
            mask = (logits.argmax(dim=1)[0] == 1).cpu().numpy()
            axes[line, column].imshow(picture)
            axes[line, column].imshow(_tint(mask, PREDICTION, 0.6))
            axes[line, column].set_title(f"{name}\nIoU {row['iou'][name]:.2f}", fontsize=8)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    save(fig, path)


def plot_shares(summary: dict, path: Path) -> None:
    """Case shares per distractor bin, stacked, so support and conflict are read against each other."""
    bins = list(summary["by_distractors"])
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    bottom = np.zeros(len(bins))
    palette = {"support": "#2E7D32", "agreement": "#1488D8", "image conflict": "#C1440E",
               "text conflict": "#B8860B", "unresolved": "#B0B7BF"}
    for case in CASES:
        values = np.array([summary["by_distractors"][b][case]["share"] for b in bins])
        ax.bar(bins, values, bottom=bottom, color=palette[case], label=case)
        bottom += values
    ax.set_xlabel("same-category instances in the frame, target included")
    ax.set_ylabel("share of pairs")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, loc="upper right", ncols=2)
    fig.suptitle("Where the modalities support and conflict, by distractor count")
    save(fig, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Support and conflict between the two modalities.")
    parser.add_argument("runs", nargs="+", type=resolve_run,
                        help="image-only run, text-only run, then one or more fusion runs; the first fusion "
                             "run is the one the cases are defined against")
    parser.add_argument("--split", choices=SPLITS, default="val")
    args = parser.parse_args(argv)
    if len(args.runs) < 3:
        parser.error("pass an image-only run, a text-only run and at least one fusion run")

    tables, models, config = {}, {}, None
    device = select_device()
    for directory in args.runs:
        run_config, summary, model = load_checkpoint(directory)
        name = configuration(run_config, summary)
        config = config or run_config
        tables[name] = shared_io.read_json(evaluation_dir(run_config, summary["run_id"], args.split) / "pairs.json")
        models[name] = model.eval().to(device)
    image, text, fusion = list(tables)[:3]
    if (image, text) != ("Image only", "Text only"):
        parser.error(f"expected the image-only then the text-only run, got {image} and {text}")

    rows = align(tables)
    summary = tally(rows, image, text, fusion)
    output = resolve_path(FIGURES) / "interaction" / args.split
    chosen = select_cases(rows, image, text, fusion)
    summary["cases"] = [{"index": i, "case": case, "ref_id": rows[i]["ref_id"], "sentence": rows[i]["sentence"],
                         "category": rows[i]["category"], "distractors": rows[i]["distractors"],
                         "iou": rows[i]["iou"]} for i, case in chosen]
    shared_io.write_json(output / "interaction.json", summary)
    plot_shares(summary, output / "shares")
    plot_cases(rows, chosen, models, build_dataloaders(config)[args.split].dataset, output / "cases")

    for case, value in summary["overall"].items():
        print(f"{case:<15} {value['pairs']:>6,}  {100 * value['share']:5.1f}%")
    for label in ("side_expressions", "other_expressions"):
        value = summary[label]
        print(f"{label:<20} {value['pairs']:>6,} pairs  fusion {value['fusion_miou']:.4f}  "
              f"image {value['image_miou']:.4f}  text {value['text_miou']:.4f}  "
              f"gain over image {100 * value['gain_over_image']:+.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
