# Model Card — Reti-ves-seg

> Research/portfolio project. **Not a medical device**; not cleared or approved. IEC 62304 / ISO 14971 wording is design-awareness only, not a compliance claim.

## Details
- **Task:** binary retinal vessel segmentation, per-pixel probability.
- **Models:** (default) from-scratch U-Net, ~31M params (per WRITEUP); (alt) `segmentation_models_pytorch` U-Net, ImageNet ResNet34 encoder, ~21M params.
- **Input:** 2 channels: CLAHE green + Frangi vesselness, padded to 608x608.
- **Loss / optimiser:** 0.5 BCE + 0.5 Dice; Adam + cosine; flip augmentation; best-val-F1 checkpoint.
- **Recipes:** scratch lr 1e-3, 120 epochs (README) ; pretrained lr 1e-4, 50 epochs. Patch 64px, 8000 patches/epoch, batch 16.
- **Checkpoint:** `checkpoints/model_drive.pth` (local, not tracked in git). Training logs `checkpoints/*_log.csv`.

## Data
DRIVE (Kaggle distribution): 20 labelled training images split 16 train / 4 val (seed 42). The 20 test images have no public labels in this distribution; no second-annotator masks. Demographics/acquisition detail: **TODO** (not recorded in repo).

## Results (FOV-masked, 4-image validation split, per README/WRITEUP)
| Metric | Scratch U-Net | smp ResNet34 |
|---|:--:|:--:|
| F1 (Dice) | 0.833 | 0.821 |
| Sensitivity | 0.821 | 0.809 |
| Specificity | 0.977 | 0.975 |
| AUC | 0.980 | 0.976 |

Three seeds (capped epochs 40 / 30): scratch 0.832 ± 0.001, pretrained 0.822 ± 0.003 (n=3, same fixed split).

**Cross-dataset (STARE, n=5, no fine-tuning):** F1 0.781, sens 0.886, spec 0.969, AUC 0.981; per-image F1 0.755–0.795. AUC is unchanged, so the F1 drop is read in the write-up as a threshold/calibration shift.

## Intended use
Teaching/reference implementation of segmentation + serving + explainability (Seg-Grad-CAM). Screening support and vessel-density work are motivations described in README, not validated uses.

## Out of scope
Diagnosis, triage, or any clinical decision. Any camera/population other than DRIVE-like images without re-validation.

## Limitations
- Tiny validation set (4 images): README warns of several points of run-to-run variance; multi-seed spread is smaller but the split is fixed.
- Both architectures degrade after their peak epoch (scratch falls to 0.45–0.6 after ~epoch 100), so best-checkpoint selection is required.
- Cross-dataset evidence is 5 STARE images only.
- Confidence % is model decisiveness, not calibrated probability of correctness.
- No subgroup analysis (e.g., by pathology, image quality): **TODO**.

## Risks and controls (ISO 14971-style)
| Hazard | Cause | Control | Status |
|---|---|---|---|
| Missed thin vessels | Low sensitivity at 0.5 threshold on DRIVE (0.821) | Overlay for human review | Open |
| Over-segmentation on new sensor | Threshold shift (STARE) | Coverage % sanity range | Open; no automatic alert |
| Misuse as diagnostic | Product-like API | README disclaimer, this card | Open |

## Verification evidence (IEC 62304 language)
Unit tests in repo root, CI lint/test/Docker smoke test, `evaluate.py` and `evaluate_stare.py` outputs, training logs. Formal software requirements specification: **TODO**.

## Next steps
Per-dataset threshold calibration; more than 4 validation images or k-fold; larger cross-dataset test; optional three-band review routing (see `CLAUDE.md`).
