"""Metrics, latency, per-pair scores and prediction overlays for one finished run. Implemented by #156
and #157.

    python -m src.evaluate <run_id> [--split testA]

Validation is the default: testA and testB are read once, after selection on val concludes. Output
goes to `results/evaluation/<run_id>/<split>/`:

    report.json   the section 29.3 metrics, the slices, parameters and inference cost
    pairs.json    one row per (image, expression) pair, in loader order, so two models can be
                  compared pair by pair: where both succeed, where only one does
    examples/     overlays chosen by a stated rule, see `select_examples`
"""

from __future__ import annotations

import argparse
import collections
import statistics
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from shared import io as shared_io
from shared.device import count_parameters, peak_memory, reset_peak_memory, select_device, synchronize
from shared.figures import save

from .data import IMAGENET_MEAN, IMAGENET_STD, build_dataloaders, collate, load_refs, prepare_annotations
from .interfaces import EVALUATION_SPLITS, EvaluationReport, RunSummary
from .metrics import PairMetrics
from .models import build_model
from .utils import evaluation_dir, report_path, run_dir as resolve_run

DISTRACTOR_BINS = ("2", "3", "4", "5", "6+")
"""Same-category instances in the frame, the referred one included. None is alone, so 2 is the floor."""

TIERS = ("correct", "difficult", "failure")


def load_checkpoint(directory: Path) -> tuple[dict, RunSummary, nn.Module]:
    """Rebuild the model of a run and restore its selected weights."""
    config = shared_io.read_yaml(directory / "config.yaml")
    summary: RunSummary = shared_io.read_json(directory / "summary.json")
    model = build_model(config["model"]["name"], **config["model"].get("args", {}))
    model.load_state_dict(torch.load(directory / "checkpoint.pt", map_location="cpu"))
    return config, summary, model


def distractor_bin(count: int) -> str:
    return "6+" if count >= 6 else str(count)


def pair_context(dataset, categories: dict[int, str]) -> list[dict]:
    """What each evaluation pair is about: its expression, category and same-category count.

    Counted over every COCO annotation of the frame, as the EDA counts it, so the slices here
    line up with the distractor figures of the report.
    """
    per_image_category = collections.Counter(
        (a["image_id"], a["category_id"]) for a in dataset.annotations.values()
    )
    rows = []
    for group in dataset.groups:
        pair = group[0]
        category = dataset.annotations[pair["ann_id"]]["category_id"]
        rows.append({
            "ref_id": pair["ref_id"],
            "image_id": pair["image_id"],
            "sentence": pair["sentence"],
            "category": categories[category],
            "distractors": per_image_category[(pair["image_id"], category)],
        })
    return rows


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[PairMetrics, list[dict]]:
    """The metrics over a split, and each pair's IoU, Dice and mask sizes in loader order.

    Masks are never kept across batches; each leaves behind four numbers per pair.
    """
    model.eval().to(device)
    metrics = PairMetrics()
    sizes: list[dict] = []
    for batch in loader:
        logits = model(batch["images"].to(device), batch["tokens"].to(device), batch["attention"].to(device))
        predictions = logits.argmax(dim=1).cpu()
        targets = batch["masks"]
        metrics.update(targets, predictions)
        area = targets[0].numel()
        for target, prediction in zip(targets, predictions):
            sizes.append({"target_area": int((target == 1).sum()) / area,
                          "predicted_area": int((prediction == 1).sum()) / area})

    rows = [{"iou": iou, "dice": dice, **size}
            for iou, dice, size in zip(metrics.scores, metrics.dice_scores, sizes)]
    return metrics, rows


def slice_means(rows: list[dict], key: str, threshold: float = 0.5) -> dict[str, dict[str, float]]:
    """Mean IoU, precision at `threshold` and pair count within each value of `key`."""
    groups: dict[str, list[float]] = {}
    for row in rows:
        groups.setdefault(str(row[key]), []).append(row["iou"])
    return {
        name: {"miou": statistics.fmean(scores),
               "precision_at_50": sum(score >= threshold for score in scores) / len(scores),
               "pairs": len(scores)}
        for name, scores in sorted(groups.items())
    }


def select_examples(rows: list[dict], per_tier: int) -> list[tuple[int, str]]:
    """Pair indices for the overlays, chosen by rule so that none is picked by hand.

    correct    the highest IoU
    difficult  IoU of at least 0.5 among the most same-category instances, the case the
               expression exists to resolve; ties go to the higher IoU
    failure    an IoU below 0.1 on a target at least the split's median size, among the most
               same-category instances: the object was large enough to see, and the model had
               others to confuse it with. Ties go to the larger prediction, a confident miss

    A pair is used once, and ties fall to loader order, so the choice is reproducible.
    """
    order = range(len(rows))
    median = statistics.median(row["target_area"] for row in rows) if rows else 0.0
    ranked = {
        "correct": sorted(order, key=lambda i: -rows[i]["iou"]),
        "difficult": sorted((i for i in order if rows[i]["iou"] >= 0.5),
                            key=lambda i: (-rows[i]["distractors"], -rows[i]["iou"])),
        "failure": sorted((i for i in order if rows[i]["iou"] < 0.1 and rows[i]["target_area"] >= median),
                          key=lambda i: (-rows[i]["distractors"], -rows[i]["predicted_area"])),
    }
    chosen: list[tuple[int, str]] = []
    used: set[int] = set()
    for tier in TIERS:
        picked = [i for i in ranked[tier] if i not in used][:per_tier]
        used.update(picked)
        chosen.extend((index, tier) for index in picked)
    return chosen


def export_overlays(model: nn.Module, dataset, rows: list[dict], chosen: list[tuple[int, str]],
                    device: torch.device, directory: Path) -> None:
    """One figure per example: the expression, the ground truth, the prediction and the errors.

    Only the chosen pairs are re-read and predicted again, so the split is never held in memory.
    """
    records = []
    for position, (index, tier) in enumerate(chosen, start=1):
        sample = dataset[index]
        batch = collate([sample])
        with torch.no_grad():
            logits = model(batch["images"].to(device), batch["tokens"].to(device), batch["attention"].to(device))
        prediction = logits.argmax(dim=1)[0].cpu()
        row = rows[index]
        figure = overlay_figure(sample["image"], sample["mask"], prediction, row, tier)
        save(figure, directory / f"example_{position}_{tier}")
        records.append({"rank": position, "tier": tier, "index": index,
                        **{key: row[key] for key in ("ref_id", "sentence", "category", "distractors", "iou")}})
    shared_io.write_json(directory / "examples.json", records)


def overlay_figure(image: Tensor, target: Tensor, prediction: Tensor, row: dict, tier: str) -> plt.Figure:
    """Image, ground truth, prediction, and the pixels that differ: missed in blue, extra in red.

    The error panel is drawn over a grey copy of the photograph, so a red shirt is not read as error.
    """
    picture = (image * IMAGENET_STD + IMAGENET_MEAN).permute(1, 2, 0).clamp(0, 1).numpy()
    truth, guess = (target == 1).numpy(), (prediction == 1).numpy()
    missed, extra = truth & ~guess, guess & ~truth

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.7))
    axes[0].imshow(picture)
    axes[0].set_title("image", fontsize=9)
    for ax, mask, colour, title in ((axes[1], truth, (0.18, 0.49, 0.2), "ground truth"),
                                    (axes[2], guess, (0.08, 0.53, 0.85), "prediction")):
        ax.imshow(picture)
        ax.imshow(_tint(mask, colour, 0.55))
        ax.set_title(title, fontsize=9)
    axes[3].imshow(picture.mean(axis=2), cmap="gray", vmin=0, vmax=1)
    axes[3].imshow(_tint(missed, (0.08, 0.53, 0.85), 0.85))
    axes[3].imshow(_tint(extra, (0.85, 0.2, 0.1), 0.85))
    axes[3].set_title(f"errors: {missed.mean() * 100:.1f}% missed, {extra.mean() * 100:.1f}% extra", fontsize=9)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{tier}: \"{row['sentence']}\"  ({row['category']}, {row['distractors']} same-category "
                 f"instances)  IoU {row['iou']:.3f}", fontsize=10)
    return fig


def _tint(mask: np.ndarray, colour: tuple[float, float, float], alpha: float) -> np.ndarray:
    layer = np.zeros((*mask.shape, 4))
    layer[mask] = (*colour, alpha)
    return layer


@torch.no_grad()
def measure_latency(model: nn.Module, dataset, device: torch.device, inference: dict) -> dict[str, float]:
    """Milliseconds per pair at each configured batch size, after warm-up, on real pairs.

    Real pairs rather than random tensors, because the cost of the text branch follows the
    expression length. Measured without autograd: a graph kept across the timed iterations is
    not part of inference.
    """
    latency = {}
    for batch_size in inference["batch_sizes"]:
        batch = collate([dataset[index] for index in range(batch_size)])
        inputs = [batch[key].to(device) for key in ("images", "tokens", "attention")]
        for _ in range(inference["warmup_batches"]):
            model(*inputs)
        synchronize(device)

        start = time.perf_counter()
        for _ in range(inference["timed_batches"]):
            model(*inputs)
        synchronize(device)
        latency[str(batch_size)] = (time.perf_counter() - start) * 1000 / (inference["timed_batches"] * batch_size)
    return latency


def evaluate(run: str | Path, split: str = "val") -> EvaluationReport:
    """Score one run on a split and write its report, per-pair scores and overlays."""
    directory = resolve_run(run)
    config, summary, model = load_checkpoint(directory)
    device = select_device()
    settings = config["evaluation"]
    threshold = float(settings.get("precision_threshold", 0.5))

    reset_peak_memory(device)
    loader = build_dataloaders(config)[split]
    _, instances = load_refs(prepare_annotations(config))
    categories = {c["id"]: c["name"] for c in instances["categories"]}

    metrics, scores = predict(model, loader, device)
    context = pair_context(loader.dataset, categories)
    rows = [{**about, **score} for about, score in zip(context, scores, strict=True)]
    for row in rows:
        row["distractor_bin"] = distractor_bin(row["distractors"])

    report: EvaluationReport = {
        "run_id": summary["run_id"],
        "model": summary["model"],
        "modalities": summary["modalities"],
        "fusion": summary["fusion"],
        "frozen_text": config["model"].get("args", {}).get("frozen_text"),
        "seed": summary["seed"],
        "split": split,
        "pairs": len(rows),
        "miou": metrics.mean_iou(),
        "dice": metrics.mean_dice(),
        "precision_at_50": metrics.precision_at(threshold),
        "precision_at": {str(t): metrics.precision_at(t) for t in (0.5, 0.6, 0.7, 0.8, 0.9)},
        "pooled_iou": metrics.pooled_iou(),
        "empty_predictions": sum(row["predicted_area"] == 0 for row in rows) / len(rows),
        "per_category_iou": {name: value["miou"] for name, value in slice_means(rows, "category", threshold).items()},
        "per_distractor": slice_means(rows, "distractor_bin", threshold),
        "parameters": count_parameters(model),
        "best_epoch": summary["best_epoch"],
        "training_seconds": summary["training_seconds"],
        "inference_ms_per_pair": measure_latency(model, loader.dataset, device, settings["inference"]),
        "peak_memory_bytes": peak_memory(device),
        "hardware": summary["hardware"],
        "commit": summary["commit"],
    }

    output = evaluation_dir(config, summary["run_id"], split)
    shared_io.write_json(report_path(config, summary["run_id"], split), report)
    shared_io.write_json(output / "pairs.json", rows)
    per_tier = max(1, int(settings.get("example_predictions", 6)) // len(TIERS))
    export_overlays(model, loader.dataset, rows, select_examples(rows, per_tier), device, output / "examples")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score one run and write its evaluation report.")
    parser.add_argument("run", help="run id, or a path to the run directory")
    parser.add_argument("--split", choices=["val", *EVALUATION_SPLITS], default="val",
                        help="testA and testB only after selection on val")
    args = parser.parse_args(argv)

    report = evaluate(args.run, args.split)
    print(f"{report['run_id']:<40} {args.split:<5} mIoU {report['miou']:.4f}  Dice {report['dice']:.4f}  "
          f"P@0.5 {report['precision_at_50']:.4f}  {report['inference_ms_per_pair']['1']:.1f} ms/pair")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
