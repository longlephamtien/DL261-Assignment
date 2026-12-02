"""Plots and tables derived from finished runs. Implemented by #158.

    python -m src.figures results/runs/*/ [--name all] [--split testA]
    python -m src.figures --pipeline

Writes `results/figures/<name>/`: the learning curves, the metrics table of the chosen split, mIoU
by same-category instance count, and `verdicts.json`, the criteria of EXPERIMENTS.md applied to
val, testA and testB. Metrics come from the evaluation reports, not from `history.json`, so run
`src.evaluate` first. The averaging and styling live in `shared.figures`.
"""

from __future__ import annotations

import argparse
from itertools import cycle
from pathlib import Path

import matplotlib.pyplot as plt

from shared import io as shared_io
from shared.figures import COLOURS, load_run, plot_curves, save, summarize

from .evaluate import DISTRACTOR_BINS
from .interfaces import EVALUATION_SPLITS, EvaluationReport, RunSummary
from .utils import report_path, resolve_path, run_dir as resolve_run

FIGURES = "results/figures"

PANELS = (("miou", "mean IoU"), ("precision_at_50", "precision at IoU 0.5"))
"""Learning-curve panels. The loss is left out: a fusion model's loss adds its branch losses, so
it is not on the same scale as a unimodal model's."""

ORDER = ("Image only", "Text only", "Simple fusion", "Cross-attention, frozen text", "Improved fusion")
"""Table and legend order: the baselines, then the fusions from simplest to the selected model."""

METRICS = ("miou", "dice", "precision_at_50", "pooled_iou")
SPLITS = ("val", *EVALUATION_SPLITS)


def configuration(config: dict, summary: RunSummary) -> str:
    """The arm a run belongs to. The E5 control shares the improved model's name, not its text."""
    name = {"image-only": "Image only", "text-only": "Text only", "simple-fusion": "Simple fusion",
            "improved-fusion": "Improved fusion"}.get(summary["model"], summary["model"])
    if summary["model"] == "improved-fusion" and config["model"]["args"].get("frozen_text"):
        return "Cross-attention, frozen text"
    return name


def rank(name: str) -> int:
    return ORDER.index(name) if name in ORDER else len(ORDER)


def describe(summary: RunSummary, history: list[dict], report: EvaluationReport, name: str) -> dict:
    """One table row, unrounded so `summarize` does not take a deviation of rounded numbers."""
    return {
        "run_id": summary["run_id"],
        "name": name,
        "seed": summary["seed"],
        "parameters": report["parameters"],
        "best_epoch": summary["best_epoch"],
        "epochs_trained": summary["epochs_trained"],
        "training_hours": summary["training_seconds"] / 3600,
        "seconds_per_epoch": sum(record["seconds"] for record in history) / len(history),
        "ms_per_pair_1": report["inference_ms_per_pair"]["1"],
        "ms_per_pair_8": report["inference_ms_per_pair"]["8"],
        **{metric: report[metric] for metric in METRICS},
    }


def table(groups: list[dict], split: str) -> str:
    """The comparison as Markdown, for the README, the page and the report."""
    lines = [
        f"| Model ({split}) | Seeds | Trainable | mIoU | Dice | P@0.5 | Best epoch | Train h | ms/pair (1, 8) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for g in groups:
        spread = (lambda m: f" ± {g[f'{m}_sd']:.4f}") if len(g["seeds"]) > 1 else (lambda m: "")
        lines.append(
            f"| {g['name']} | {len(g['seeds'])} | {g['parameters']:,} | {g['miou_mean']:.4f}{spread('miou')} "
            f"| {g['dice_mean']:.4f}{spread('dice')} | {g['precision_at_50_mean']:.4f} | {g['best_epoch']} "
            f"| {g['training_hours_mean']:.2f} | {g['ms_per_pair_1_mean']:.1f}, {g['ms_per_pair_8_mean']:.2f} |"
        )
    return "\n".join(lines)


def plot_distractors(reports: dict[str, dict[str, EvaluationReport]], split: str, path: Path) -> None:
    """mIoU against same-category instance count: where the expression is needed most."""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for (name, by_split), colour in zip(reports.items(), cycle(COLOURS)):
        slices = by_split[split]["per_distractor"]
        bins = [b for b in DISTRACTOR_BINS if b in slices]
        ax.plot(bins, [slices[b]["miou"] for b in bins], marker="o", color=colour, label=name)
    ax.set_xlabel("same-category instances in the frame, target included")
    ax.set_ylabel("mean IoU")
    ax.set_ylim(0, None)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.suptitle(f"mIoU by distractor count, {split}")
    save(fig, path)


def verdicts(reports: dict[str, dict[str, EvaluationReport]]) -> list[dict]:
    """The conclusion criteria of EXPERIMENTS.md, applied to the measured mIoU.

    Each entry keeps the deltas in percentage points, so the report can cite them directly.
    """
    def miou(name: str, split: str) -> float:
        return reports[name][split]["miou"]

    def delta(high: str, low: str) -> dict[str, float]:
        return {split: round(100 * (miou(high, split) - miou(low, split)), 2) for split in SPLITS}

    found: list[dict] = []
    if {"Image only", "Text only", "Simple fusion"} <= reports.keys():
        over_image, over_text = delta("Simple fusion", "Image only"), delta("Simple fusion", "Text only")
        found.append({
            "experiment": "E2 simple fusion against both unimodal baselines",
            "delta_over_image": over_image, "delta_over_text": over_text,
            "supported": over_image["val"] >= 1 and over_text["val"] >= 1
                         and all(over_image[s] > 0 and over_text[s] > 0 for s in EVALUATION_SPLITS),
        })
    if {"Simple fusion", "Improved fusion"} <= reports.keys():
        gain = delta("Improved fusion", "Simple fusion")
        found.append({
            "experiment": "E3 improved fusion against simple fusion",
            "delta": gain,
            "supported": gain["val"] >= 2 and all(gain[s] >= -1 for s in EVALUATION_SPLITS),
        })
    if {"Image only", "Improved fusion"} <= reports.keys():
        drop = delta("Improved fusion", "Image only")
        by_count = {split: {b: round(100 * (reports["Improved fusion"][split]["per_distractor"][b]["miou"]
                                            - reports["Image only"][split]["per_distractor"][b]["miou"]), 2)
                            for b in DISTRACTOR_BINS}
                    for split in SPLITS}
        found.append({
            "experiment": "E4 removing the text: improved fusion against image only",
            "delta": drop, "delta_by_distractors": by_count,
            "supported": all(drop[s] > 0 for s in SPLITS),
        })
    if {"Simple fusion", "Cross-attention, frozen text"} <= reports.keys():
        fusion = delta("Cross-attention, frozen text", "Simple fusion")
        found.append({
            "experiment": "E5 the fusion operation alone: cross-attention against late concatenation, text frozen",
            "delta": fusion,
            "supported": fusion["val"] > 0 and any(fusion[s] > 0 for s in EVALUATION_SPLITS)
                         and all(fusion[s] >= -1 for s in EVALUATION_SPLITS),
        })
        if "Improved fusion" in reports:
            found.append({"experiment": "E5 remainder: fine-tuning the text encoder under cross-attention",
                          "delta": delta("Improved fusion", "Cross-attention, frozen text")})
    if {"Image only", "Text only", "Improved fusion"} <= reports.keys():
        found.append({
            "experiment": "E6 the selected model on both held-out splits",
            "supported": all(miou("Improved fusion", s) > max(miou("Image only", s), miou("Text only", s))
                             for s in EVALUATION_SPLITS),
            "miou": {s: round(miou("Improved fusion", s), 4) for s in EVALUATION_SPLITS},
        })
    return found


BLUE, DARK, RUST, GREEN, GREY = "#1488D8", "#030391", "#C1440E", "#2E7D32", "#55606B"

# (key, x, y, width, height, title, detail, colour): the multimodal form of section 31.
BOXES = [
    ("raw", 0.3, 5.2, 2.4, 1.15, "Raw paired data", "RefCOCO (UNC): image,\nexpression, polygon by ann_id", GREY),
    ("pre", 3.2, 5.2, 2.4, 1.15, "Preprocessing", "resize 320x320, mask by\nnearest, flip swaps left/right", GREY),
    ("load", 6.1, 5.2, 2.4, 1.15, "Data loader", "image 3x320x320, tokens\nN x L + attention, mask", GREY),
    ("vision", 9.1, 6.0, 2.6, 1.0, "Image encoder", "MobileNetV3 (DeepLabV3)\n960 x 20 x 20, stride 16", BLUE),
    ("text", 9.1, 4.6, 2.6, 1.0, "Text encoder", "DistilBERT, one state\nper token, L x 768", BLUE),
    ("fusion", 12.3, 5.2, 2.6, 1.15, "Fusion", "late concat (pooled) or\ncross-attention per position", DARK),
    ("loss", 12.3, 2.6, 2.6, 1.15, "Loss", "CE + Dice on fused mask\n+ 0.5 x (image + text heads)", RUST),
    ("opt", 9.1, 2.6, 2.6, 1.15, "Optimization", "AdamW 3e-4, text 2e-5,\ncosine over 10 epochs", RUST),
    ("pred", 6.1, 2.6, 2.4, 1.15, "Prediction", "mask head, bilinear to\n320x320, argmax", BLUE),
    ("eval", 3.2, 2.6, 2.4, 1.15, "Evaluation", "per-pair IoU, Dice, P@0.5\nval each epoch", GREEN),
    ("report", 0.3, 2.6, 2.4, 1.15, "Reporting", "best val checkpoint;\ntestA, testB read once", GREEN),
]

ARROWS = [("raw", "pre"), ("pre", "load"), ("load", "vision"), ("load", "text"), ("vision", "fusion"),
          ("text", "fusion"), ("fusion", "loss"), ("loss", "opt"), ("opt", "pred"), ("pred", "eval"),
          ("eval", "report")]


def plot_pipeline(path: Path) -> None:
    """The pipeline diagram of the report, which depends on no run."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    boxes = {key: (x, y, w, h) for key, x, y, w, h, *_ in BOXES}
    fig, ax = plt.subplots(figsize=(13.2, 4.6))
    for key, x, y, w, h, title, detail, colour in BOXES:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.12",
                                    linewidth=1.4, edgecolor=colour, facecolor=colour + "14"))
        ax.text(x + w / 2, y + h - 0.27, title, ha="center", va="center", fontsize=10,
                fontweight="bold", color=colour)
        ax.text(x + w / 2, y + 0.36, detail, ha="center", va="center", fontsize=7.2, color="#333333")

    def anchor(key: str, side: str) -> tuple[float, float]:
        x, y, w, h = boxes[key]
        return {"left": (x, y + h / 2), "right": (x + w, y + h / 2),
                "top": (x + w / 2, y + h), "bottom": (x + w / 2, y)}[side]

    for start, end in ARROWS:
        (sx, sy, _, sh), (ex, ey, _, eh) = boxes[start], boxes[end]
        if abs((sy + sh / 2) - (ey + eh / 2)) < 0.05 or start in ("load", "vision", "text"):
            forward = sx < ex
            tail, head = anchor(start, "right" if forward else "left"), anchor(end, "left" if forward else "right")
        else:
            tail, head = anchor(start, "bottom"), anchor(end, "top")
        ax.add_patch(FancyArrowPatch(tail, head, arrowstyle="-|>", mutation_scale=11, linewidth=1.2,
                                     color=GREY))
    ax.text(15.1, 5.75, "per pair", fontsize=8, style="italic", color=DARK, ha="left", va="center")
    ax.text(15.1, 3.15, "per batch", fontsize=8, style="italic", color=RUST, ha="left", va="center")
    ax.set_xlim(0, 16.2)
    ax.set_ylim(2.3, 7.3)
    ax.axis("off")
    save(fig, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export curves, the metrics table and the verdicts.")
    parser.add_argument("runs", nargs="*", type=resolve_run, help="run ids, or paths to the run directories")
    parser.add_argument("--pipeline", action="store_true", help="write the pipeline diagram and stop")
    parser.add_argument("--name", default="all", help="comparison directory")
    parser.add_argument("--split", choices=SPLITS, default="val", help="split of the table and slices")
    args = parser.parse_args(argv)
    if args.pipeline:
        plot_pipeline(resolve_path(FIGURES) / "pipeline")
        return 0
    if not args.runs:
        parser.error("give at least one run, or --pipeline")

    histories: dict[str, list[list[dict]]] = {}
    reports: dict[str, dict[str, EvaluationReport]] = {}
    rows = []
    for directory in args.runs:
        config, summary, history = load_run(directory)
        name = configuration(config, summary)
        by_split = {}
        for split in SPLITS:
            path = report_path(config, summary["run_id"], split)
            if not path.is_file():
                parser.error(f"{summary['run_id']} has no {split} report; run python -m src.evaluate first")
            by_split[split] = shared_io.read_json(path)
        if name in reports:
            parser.error(f"two runs of {name} with one seed each; pass one, or extend `verdicts` to seeds")
        histories.setdefault(name, []).append(history)
        reports[name] = by_split
        rows.append(describe(summary, history, by_split[args.split], name))

    histories = dict(sorted(histories.items(), key=lambda item: rank(item[0])))
    reports = dict(sorted(reports.items(), key=lambda item: rank(item[0])))
    output = resolve_path(FIGURES) / args.name
    plot_curves(histories, output / "learning_curves", PANELS)
    plot_distractors(reports, args.split, output / f"distractors_{args.split}")

    groups = summarize(rows, (*METRICS, "training_hours", "ms_per_pair_1", "ms_per_pair_8"), ("name",),
                       carry=("parameters", "best_epoch"))
    groups.sort(key=lambda group: rank(group["name"]))
    shared_io.write_json(output / f"metrics_{args.split}.json", {"rows": rows, "configurations": groups})
    found = verdicts(reports)
    shared_io.write_json(output / "verdicts.json", found)

    print(table(groups, args.split))
    print()
    for verdict in found:
        status = {True: "supported", False: "NOT supported", None: "measured"}[verdict.get("supported")]
        print(f"{verdict['experiment']}: {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
