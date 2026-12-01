# Assignment 3 experiment plan

This plan tests whether the referring expression contributes information beyond the
RGB image, and whether token-level cross-attention uses that information better than
a pooled late-fusion representation.

## Common protocol

All experiments use the RefCOCO UNC split and the committed image-level split in
[`splits/refcoco-unc.json`](splits/refcoco-unc.json). All expressions and target
objects from one image remain in the same partition. Training uses one expression
sampled per object per epoch; validation and test use every expression. No test result
is used for model selection.

Unless an experiment explicitly changes a factor below, it fixes:

- input: 320 x 320 RGB image, tokenized with `distilbert-base-uncased`;
- loader: batch size 8, four workers, the declared horizontal-flip augmentation with
  left/right expression rewriting;
- optimization: AdamW, learning rate `3e-4` (`2e-5` for a fine-tuned text encoder),
  weight decay `0.05`, cosine schedule,
  combined cross-entropy plus Dice loss, 10 epochs, and early stopping patience 5;
- split and evaluation: train for fitting, val for selection, and one final evaluation
  on testA (people-heavy) and testB (non-person); and
- reporting: mean per-pair IoU (mIoU, primary), mean per-pair Dice (secondary), and
  precision at IoU >= 0.5, all on the foreground. Every arm runs seed 0 and reports its single
  measured value; where a second seed was completed, report mean and standard deviation.

The primary comparison is mIoU. Dice and precision@0.5 are supporting metrics, and
pooled pixel IoU is retained only as a diagnostic because it is dominated by large
objects. Results are also stratified by testA/testB and by same-category distractor
count when predictions are available.

## Planned experiments

| ID | Hypothesis | Changed factor | Fixed factors | Metrics | Conclusion criterion |
| --- | --- | --- | --- | --- | --- |
| E0 | The data and evaluation pipeline are deterministic and preserve the pairing contract. | None in the model; run split, loader, shape, and metric checks. | All dataset and protocol settings. | Split overlap, paired counts, target-mask validity, mIoU/Dice unit-test outputs. | Pass only if image sets are disjoint, every selected pair has image/text/mask, and metric checks match their hand-computed values. |
| E1-A | The image contains useful object and boundary information, but cannot reliably identify the referred instance among same-category distractors. | Remove modality B: image-only DeepLabV3-MobileNetV3. | Vision preprocessing, loss, optimizer, epochs, split, and evaluation. | Val/testA/testB mIoU, Dice, precision@0.5; distractor-count slices. | The baseline is valid if it trains and produces non-trivial masks; its gap to fusion estimates the value of language. |
| E1-B | A short expression supplies spatial and size priors but cannot reconstruct the exact mask without pixels. | Remove modality A: text-only DistilBERT mask predictor. | Text tokenizer, loss, optimizer, epochs, split, and evaluation. | Same metrics and slices as E1-A. | The baseline is valid if it trains; substantially lower mIoU than image-only or fusion supports the claim that text alone is insufficient. |
| E2 | Combining both modalities should improve referred-instance selection over either unimodal baseline. | Add both modalities with pooled sentence embedding broadcast and concatenated at the visual feature map (simple late fusion). | Same split, input size, loss, optimizer, epochs, and evaluation; text encoder frozen. | Same metrics, seed 0. | Fusion is useful if val mIoU exceeds both unimodal baselines by at least 1 percentage point and testA and testB agree in direction. |
| E3 | Letting each visual position attend to the expression tokens should resolve spatial words and distractors better than pooled fusion. | Replace late concatenation with visual-to-text cross-attention and fine-tune the text encoder: two factors, separated by E5. | Same vision backbone, input pipeline, split, loss, optimizer, epochs, and evaluation; 8 attention heads. | Same metrics and seed as E2; also compare testA versus testB. | Improved fusion is preferred if val mIoU is at least 2 percentage points above E2, with no more than a 1-point drop on either test split. |
| E4 (ablation) | The language modality is necessary for selecting the referred instance, not merely for regularization. | Remove text: the image-only model. | Vision trunk, input pipeline, loss, optimizer, epochs, split, and evaluation. The head is not fixed: image-only keeps the pretrained ASPP head, so the measured drop is the one against a stronger image model. | Delta mIoU, Dice, and precision@0.5: improved fusion minus image-only, overall and by distractor count. | The modality ablation supports the hypothesis if removing text lowers mIoU on val and on both testA and testB; a larger drop for more distractors is additional evidence. |
| E5 (ablation) | Token-level interaction, rather than fine-tuning the text encoder, is responsible for the improved result. | Cross-attention in place of late concatenation, text encoder frozen in both (`improved-fusion` with `model.args.frozen_text=true`, against `simple-fusion`). | Same encoders, frozen text, decoder, optimizer, loss, split, evaluation, and seed; only the fusion operation changes (6.22M against 5.58M trainable parameters). | Delta mIoU, Dice, and precision@0.5 of the control against E2, and of E3 against the control, which isolates fine-tuning. | The fusion ablation supports the hypothesis if the control beats E2 on val mIoU and the improvement is reproduced on at least one held-out test split without a >1-point regression on the other. |
| E6 | The selected fusion does not only exploit the dominant person category. | No training change; evaluate the selected checkpoint separately on testA and testB. | Selected model, checkpoint, split, and all preprocessing. | mIoU, Dice, precision@0.5 on testA and testB; category/distractor slices. | Generalization is credible if the selected fusion beats the relevant unimodal baseline on both testA and testB; report any category-specific failure rather than pooling it away. |

E4 and E5 are the required ablations: E4 removes a modality and E5 changes the
fusion component. E4 reuses the planned image-only baseline. E5 adds one run, the
frozen-text cross-attention control, because E2 and E3 differ in two factors. If the
control is not finished in time, E3 against E2 is reported as a joint change and no
part of it is attributed to the fusion operation.

## Decision and reporting rules

The improved model is selected using validation mIoU only. If two configurations are
within 1 percentage point, prefer the cheaper configuration. After selection, run the selected checkpoint once
on testA and testB and report both separately. Conclusions must state whether each
hypothesis was supported, mixed, or not supported; a non-significant or inconsistent
change is not described as an improvement.

The plan does not tune on testA/testB, change the split after seeing results, or claim
statistical significance: one seed leaves the seed-to-seed spread unmeasured. Seed-level values, checkpoint epoch,
wall time, parameter count, and failed/early-stopped runs are retained with each
result.

## Compute and schedule

Measured on the real training pass, loader included, on an Apple M4 Pro at batch size 8
(200 training and 100 validation steps per arm, extrapolated). One epoch is 5,300 training
and 1,355 validation steps; early stopping can only shorten a run.

| Arm | Trainable | Minutes per epoch | Hours, 10 epochs |
| --- | ---: | ---: | ---: |
| E3 `improved-fusion` | 72,586,676 | 18.6 | 3.1 |
| E2 `simple-fusion` | 5,582,516 | 13.0 | 2.2 |
| E1-A `image-only` | 11,020,594 | 12.2 | 2.0 |
| E1-B `text-only` | 67,937,792 | 5.7 | 1.0 |
| E5 `improved-fusion`, `frozen_text=true` | 6,223,796 | 14.2 | 2.4 |
| **Total** | | | **10.6** |

The four required models take 8.3 hours and run first; the E5 control runs last.
[`scripts/experiments.sh`](scripts/experiments.sh) runs the queue in that order.

## Changes since the proposal

Made on 2026-12-01, before any main run and without reading testA or testB.

| Change | Reason |
| --- | --- |
| One seed per arm instead of three for the fusion models, and 10 epochs instead of 20, with the cosine schedule spanning the 10 | The prototype estimate in `results/compute.json` omits validation and loading. At the measured rates the original matrix takes 37.6 hours |
| `text_lr` of `2e-5` for a fine-tuned text encoder | At `3e-4` the encoder collapses: after 1,000 steps text-only reaches mIoU 0.046 on the first 1,200 validation pairs, against 0.183 at `2e-5` |
| E5 control added | E2 and E3 differ in the fusion operation and in freezing the text encoder |
| mIoU and Dice are foreground-only | The proposal says foreground and background; background covers about nine tenths of a frame at the median and would inflate every score |

The draft's text-only result, an empty mask, came from that learning rate rather than from
the modality, so the draft's one-epoch runs are not reused.
