# Assignment 3

Text-guided segmentation on RefCOCO: given an image and a natural-language expression naming one
object in it, predict the mask of that object alone.

| Deliverable | Link |
| --- | --- |
| Assignment page | <https://longlephamtien.github.io/DL261-Assignment/assignments/assignment-3/> |
| Dataset proposal | [`PROPOSAL.md`](PROPOSAL.md) |
| Experiment plan | [`EXPERIMENTS.md`](EXPERIMENTS.md) |
| Report | [`report/report.pdf`](report/report.pdf) |
| Slides | [`presentation/presentation.pdf`](presentation/presentation.pdf) |
| Presentation video | <https://youtu.be/HIbhRVFHoZc> |
| Checkpoints | <https://huggingface.co/longlephamtien/DL261-Assignment/tree/main/assignment-3/runs> |
| AI usage | [`AI_USAGE.md`](../../AI_USAGE.md) |

## Workflow

Set up the environment first, see [assignments](../README.md). No account is needed: the RefCOCO
annotations and the COCO images are both public.

```sh
cd assignment-3

# 1. annotations: fetch refcoco.zip, verify its checksum, unpack
python -m src.data --config configs/base.yaml --annotations

# 2. split: materialise the UNC partition as splits/refcoco-unc.json and check it
python -m src.data --config configs/base.yaml --split

# 3. statistics: write results/eda/distribution.json, which every number in the proposal comes from
python -m src.data --config configs/base.yaml --stats

# 4. images: fetch only the 19,994 frames the expressions refer to
python -m src.data --config configs/base.yaml

# 5. train: one model config per invocation
python -m src.train --config configs/image-only.yaml
python -m src.train --config configs/simple-fusion.yaml --set seed=1

# 6. or every run of EXPERIMENTS.md, resumable
bash scripts/experiments.sh

# 7. evaluate: every finished run on val, then testA and testB once selection is done
python -m src.evaluate improved-fusion-seed0-20261201-223515 --split testA
bash scripts/evaluate_all.sh            # all runs, all three splits, resumable

# 8. compare: curves, the table and the EXPERIMENTS.md verdicts; then support and conflict
python -m src.figures results/runs/*/ --split testA
python -m src.interaction results/runs/image-only-*/ results/runs/text-only-*/ \
    results/runs/improved-fusion-seed0-20261201-223515/ results/runs/simple-fusion-*/ --split testB
python -m src.errors improved-fusion-seed0-20261201-223515 --split testB   # failure groups, per model
```

Step 1 refuses an archive whose SHA-256 does not match the one committed in `configs/base.yaml`.
The original host no longer resolves, so the configured URL is the Internet Archive copy of that
exact path; checking it is what makes an archived mirror usable as a source.

Step 2 commits the partition so a reported number is traceable without re-downloading, and
refuses a split whose image lists overlap.

Step 4 fetches images in parallel rather than the 13.5 GB COCO training archive, because RefCOCO
reads 19,994 of its 82,783 frames. Measured here: 59 images per second against 4.3 MB/s for the
archive.

## Reproducibility

Every reported run was trained on an Apple M4 Pro (14 cores, 48 GB, MPS backend) with Python
3.12.0, PyTorch 2.14.0, torchvision 0.29.0, transformers 5.23.0, NumPy 2.5.3 and pycocotools
2.0.11, at seed 0, from commit `9a285c1f`. The whole matrix is one command and took 10.5 hours:

```sh
bash scripts/experiments.sh        # the five arms, resumable
bash scripts/evaluate_all.sh       # val, testA and testB for every run
python -m src.figures results/runs/*/ --split testA
python -m src.figures results/runs/*/ --split testB
python -m src.figures --pipeline
```

The MPS backend has no deterministic kernel for the interpolation the vision branch uses, so a
rerun of the same seed will not reproduce its number exactly. Re-scoring the published checkpoints
does: every evaluation reproduces the validation mIoU recorded during training to within 4e-8.

### Pretrained weights

| Encoder | Source | Version |
| --- | --- | --- |
| MobileNetV3-Large DeepLabV3 | torchvision `DeepLabV3_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1` | [`deeplabv3_mobilenet_v3_large-fc3c493d.pth`](https://download.pytorch.org/models/deeplabv3_mobilenet_v3_large-fc3c493d.pth) |
| DistilBERT | Hugging Face `distilbert-base-uncased` | revision `12040accade4e8a0f71eabdb258fecc2e7e948be` |

The image encoder keeps the DeepLabV3 trunk; image only also keeps its ASPP head, with the final
convolution replaced for two classes. The text encoder and its tokenizer load from the same
revision.

### Checkpoints

Publishing and reconstruction are the shared mechanism, documented in
[shared](../shared/README.md). All five runs go up in one invocation:

```sh
python -m src.publish results/runs/*/ --dry-run   # check first, upload nothing
python -m src.publish results/runs/*/
```

Each run becomes one Hub commit carrying `checkpoint.pt`, the resolved `config.yaml`,
`environment.json`, `history.json`, `summary.json`, the testA and testB evaluation reports with
their overlays, and a `checksums.json` holding the SHA-256 of every file beside it.

### Configurations

| Configuration | Built from |
| --- | --- |
| Image only | `configs/image-only.yaml` |
| Text only | `configs/text-only.yaml` |
| Simple fusion | `configs/simple-fusion.yaml` |
| Cross-attention, frozen text | `configs/improved-fusion.yaml` + `model.args.frozen_text=true` |
| Improved fusion | `configs/improved-fusion.yaml` |

Every configuration reads the committed split `splits/refcoco-unc.json`.

### Traceability

| Configuration | Seed | Run ID | Best epoch | Val mIoU | testA mIoU | testB mIoU | Commit |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| Improved fusion | 0 | `improved-fusion-seed0-20261201-223515` | 10 | 0.5519 | 0.5663 | 0.5308 | `9a285c1f` |
| Cross-attention, frozen text | 0 | `improved-fusion-seed0-20261202-091207` | 10 | 0.5408 | 0.5617 | 0.5166 | `9a285c1f` |
| Simple fusion | 0 | `simple-fusion-seed0-20261202-013710` | 10 | 0.5044 | 0.5212 | 0.4810 | `9a285c1f` |
| Image only | 0 | `image-only-seed0-20261202-034818` | 10 | 0.2364 | 0.2548 | 0.2273 | `9a285c1f` |
| Text only | 0 | `text-only-seed0-20261202-055338` | 4 | 0.2147 | 0.1981 | 0.2524 | `9a285c1f` |

## Layout

```
PROPOSAL.md     the dataset proposal, section 27
configs/        base.yaml plus one file per model
scripts/        experiments.sh, the training queue
splits/         the committed UNC partition
notebooks/      eda.ipynb, compute.ipynb
results/eda/    distribution.json, findings.json, and the figures
tests/          contract tests
src/
  interfaces.py   the paired batch, the encoder, fusion and evaluation contracts
  data.py         download, checksum, split, pair statistics, dataset and loaders
  metrics.py      per-pair IoU and Dice
  models/         registry; one module per modality and the fusions
  train.py        training entry point, shared by every model
  evaluate.py     metrics, latency and prediction overlays
  figures.py      curves, the comparison table and the verdicts of EXPERIMENTS.md
  interaction.py  support and conflict cases between the modalities
  errors.py       failures of one run, grouped by rule
  publish.py      upload a run to the Hub
  utils.py        configuration, paths, run directories
```

## Interfaces

Write against `src/interfaces.py`, not against another module's implementation, so the encoder,
fusion and evaluation work can proceed in parallel. Every stub raises `NotImplementedError`
naming the issue that fills it.

Every model takes `(images, tokens, attention)` and returns per-pixel logits `(N, 2, H, W)`. A
unimodal baseline ignores the argument it does not read, so one training pass serves all four and
the two baselines cannot drift apart from the fusion models through a change applied to only one.

Expressions are encoded by the text encoder's own tokenizer (`input.tokenizer`), so token ids
index the pretrained embedding. The fusion models also carry one prediction head per modality;
each is supervised by its own loss, added to the fused loss at `train.branch_weight`, as section
29.2 requires.

`src.evaluate` writes `results/evaluation/<run_id>/<split>/`: `report.json` with mIoU, Dice,
precision at 0.5 to 0.9, slices by category and by same-category instance count, parameters and
inference cost; `pairs.json` with one row per pair in loader order, so two models can be compared
pair by pair; and `examples/`, overlays chosen by the rule in `select_examples` rather than by
hand: the best pairs, correct pairs among the most distractors, and misses on targets of at
least median size among the most distractors.

Tests cover the split guarantee, the subset rule, the tokenizer, the batch contract, the metrics,
the per-modality losses and every model's output contract:

```sh
python -m pytest tests/ -q
```

`notebooks/compute.ipynb` measures the per-step and per-pair cost of all four models and writes
`results/compute.json`. It selects CUDA, then MPS, then CPU, and picks the attention kernel to
match, since the Apple backend has none that supports dropout.

## Artifacts

| Artifact | Location | In git |
| --- | --- | --- |
| RefCOCO annotations | `data/refcoco/` | no, re-downloadable and checksummed |
| COCO images | `data/images/` | no, licensed per image |
| Committed split | `splits/refcoco-unc.json` | yes |
| Run directory | `results/runs/<run_id>/` | no |
| Measured statistics | `results/eda/distribution.json` | yes |
| EDA findings | `results/eda/findings.json` | yes |
| Measured cost | `results/compute.json` | yes |
