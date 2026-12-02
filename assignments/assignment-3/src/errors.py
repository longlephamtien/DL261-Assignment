"""Error analysis of one run: every failure assigned to one group by rule. Implemented by #110.

    python -m src.errors <run_id> [--split testA]

A failure is a pair whose IoU is below 0.5, the threshold of the evaluation. Each failure's
prediction P is compared, at the input resolution, with three regions of its frame: the target T,
the other instances of the target's category D (the distractors), and everything else. The first
rule that matches names the group:

    empty           P is empty or under 5% of the target's size: the model found next to nothing
    wrong instance  most of P lies on one or more distractors, and more of it than on T: the model
                    found the category and chose the wrong member of it
    merged          P covers at least half of T, and at least a fifth of P lies on distractors:
                    the right object, fused with its neighbours
    partial         at least 70% of P lies on T, yet it covers under half of T: the right object,
                    under-segmented
    spill           P covers at least half of T and spills onto other categories or background
    off target      none of the above: P lies mostly on other categories or background

Writes `results/figures/errors/<model>/<split>/`: `errors.json` with each group's count, share of
failures and of all pairs, median target size and distractor count, and the share whose
expression names a side; and `examples.png`, the two clearest members of each group: the lowest
IoU among targets at least the split's median size, so that no example is a target too small to
see.
"""

from __future__ import annotations

import argparse
import collections
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils
from torch.utils.data import DataLoader, Subset

from shared import io as shared_io
from shared.device import select_device
from shared.figures import save

from .data import IMAGENET_MEAN, IMAGENET_STD, collate, build_dataloaders
from .evaluate import _tint, load_checkpoint
from .figures import FIGURES, SPLITS, configuration
from .interaction import names_a_side
from .utils import evaluation_dir, resolve_path, run_dir as resolve_run

THRESHOLD = 0.5
GROUPS = ("empty", "wrong instance", "merged", "partial", "spill", "off target")


def classify(predicted: int, on_target: int, on_distractors: int, target: int) -> str:
    """The group of one failure, from pixel counts: |P|, |P∩T|, |P∩D| and |T|."""
    if predicted < 0.05 * target:
        return "empty"
    precision, recall = on_target / predicted, on_target / max(target, 1)
    if on_distractors > on_target and on_distractors >= 0.5 * predicted:
        return "wrong instance"
    if recall >= 0.5:
        return "merged" if on_distractors >= 0.2 * predicted else "spill"
    if precision >= 0.7:
        return "partial"
    return "off target"


def distractor_mask(dataset, pair: dict, size: tuple[int, int]) -> np.ndarray:
    """Every other instance of the target's category in the frame, at the input resolution."""
    target = dataset.annotations[pair["ann_id"]]
    height, width = dataset.shapes[pair["image_id"]]
    union = np.zeros(size, dtype=bool)
    for other in dataset.by_image[pair["image_id"]]:
        if other["id"] == target["id"] or other["category_id"] != target["category_id"]:
            continue
        segmentation = other["segmentation"]
        rles = (mask_utils.frPyObjects(segmentation, height, width) if isinstance(segmentation, list)
                else [mask_utils.frPyObjects(segmentation, height, width)]
                if isinstance(segmentation.get("counts"), list) else [segmentation])
        raster = Image.fromarray(mask_utils.decode(mask_utils.merge(rles)) * 255)
        union |= np.array(raster.resize(size[::-1], Image.NEAREST)) > 127
    return union


@torch.no_grad()
def measure(model, dataset, indices: list[int], device: torch.device, batch_size: int = 16) -> list[dict]:
    """Pixel counts of each failure's prediction against target and distractors."""
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, collate_fn=collate, num_workers=4)
    counts, position = [], 0
    for batch in loader:
        logits = model(*(batch[key].to(device) for key in ("images", "tokens", "attention")))
        predictions = (logits.argmax(dim=1) == 1).cpu().numpy()
        targets = (batch["masks"] == 1).numpy()
        for prediction, target in zip(predictions, targets):
            pair = dataset.groups[indices[position]][0]
            distractors = distractor_mask(dataset, pair, target.shape) & ~target
            counts.append({"predicted": int(prediction.sum()), "on_target": int((prediction & target).sum()),
                           "on_distractors": int((prediction & distractors).sum()), "target": int(target.sum())})
            position += 1
    return counts


def summarise(rows: list[dict], total: int) -> dict:
    """Per group: how often, how large and how crowded its targets are, how often a side is named."""
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    return {
        group: {
            "failures": len(members),
            "share_of_failures": len(members) / len(rows),
            "share_of_pairs": len(members) / total,
            "median_target_area": statistics.median(m["target_area"] for m in members),
            "median_distractors": statistics.median(m["distractors"] for m in members),
            "names_a_side": sum(names_a_side(m["sentence"]) for m in members) / len(members),
        }
        for group in GROUPS if (members := groups.get(group))
    }


def plot_examples(model, dataset, rows: list[dict], pairs: list[dict], device: torch.device, path: Path,
                  per_group: int = 2) -> list[dict]:
    """Two failures per group, by the rule in the module docstring: target green, distractors
    orange, the prediction outlined in blue so that it never hides what lies under it."""
    median = statistics.median(row["target_area"] for row in pairs)
    chosen = []
    for group in GROUPS:
        members = sorted((r for r in rows if r["group"] == group and r["target_area"] >= median),
                         key=lambda r: (r["iou"], -r["target_area"]))
        seen: set[int] = set()
        for row in members:
            if row["ref_id"] not in seen:
                seen.add(row["ref_id"])
                chosen.append(row)
            if len(seen) == per_group:
                break

    columns = 4
    lines = -(-len(chosen) // columns)
    fig, axes = plt.subplots(lines, columns, figsize=(3.2 * columns, 3.5 * lines), squeeze=False)
    for ax, row in zip(axes.flat, chosen):
        sample = dataset[row["index"]]
        batch = collate([sample])
        with torch.no_grad():
            logits = model(*(batch[key].to(device) for key in ("images", "tokens", "attention")))
        prediction = (logits.argmax(dim=1)[0] == 1).cpu().numpy()
        target = sample["mask"].numpy() == 1
        distractors = distractor_mask(dataset, dataset.groups[row["index"]][0], target.shape) & ~target
        picture = (sample["image"] * IMAGENET_STD + IMAGENET_MEAN).permute(1, 2, 0).clamp(0, 1).numpy()
        ax.imshow(picture)
        ax.imshow(_tint(distractors, (0.93, 0.55, 0.1), 0.45))
        ax.imshow(_tint(target, (0.18, 0.62, 0.2), 0.5))
        if prediction.any():
            ax.contour(prediction, levels=[0.5], colors=["#0B3FD6"], linewidths=1.8)
        ax.set_title(f"{row['group']}, IoU {row['iou']:.2f}\n\"{row['sentence']}\"", fontsize=8)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in list(axes.flat)[len(chosen):]:
        ax.axis("off")
    save(fig, path)
    return [{key: row[key] for key in ("group", "ref_id", "sentence", "category", "distractors", "iou")}
            for row in chosen]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Group the failures of one run.")
    parser.add_argument("run", type=resolve_run, help="run id, or a path to the run directory")
    parser.add_argument("--split", choices=SPLITS, default="val")
    args = parser.parse_args(argv)

    config, summary, model = load_checkpoint(args.run)
    device = select_device()
    model.eval().to(device)
    pairs = shared_io.read_json(evaluation_dir(config, summary["run_id"], args.split) / "pairs.json")
    dataset = build_dataloaders(config)[args.split].dataset
    dataset.by_image = collections.defaultdict(list)
    for annotation in dataset.annotations.values():
        dataset.by_image[annotation["image_id"]].append(annotation)

    failures = [index for index, row in enumerate(pairs) if row["iou"] < THRESHOLD]
    rows = []
    for index, counts in zip(failures, measure(model, dataset, failures, device), strict=True):
        rows.append({"index": index, **pairs[index], **counts, "group": classify(
            counts["predicted"], counts["on_target"], counts["on_distractors"], counts["target"])})

    slug = configuration(config, summary).lower().replace(", ", "-").replace(" ", "-")
    output = resolve_path(FIGURES) / "errors" / slug / args.split
    result = {
        "run_id": summary["run_id"],
        "split": args.split,
        "threshold": THRESHOLD,
        "pairs": len(pairs),
        "failures": len(rows),
        "groups": summarise(rows, len(pairs)),
    }
    result["examples"] = plot_examples(model, dataset, rows, pairs, device, output / "examples")
    shared_io.write_json(output / "errors.json", result)

    print(f"{summary['run_id']} {args.split}: {len(rows):,} failures of {len(pairs):,} pairs")
    for group, value in result["groups"].items():
        print(f"  {group:<15} {value['failures']:>5,}  {100 * value['share_of_failures']:5.1f}% of failures  "
              f"target {100 * value['median_target_area']:4.1f}%  distractors {value['median_distractors']:>4}  "
              f"side word {100 * value['names_a_side']:4.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
