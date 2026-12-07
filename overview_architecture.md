# Architecture overview — Reti-ves-seg

## Purpose
Segment retinal vessels in fundus images (DRIVE), return an overlay plus label-free quality scores. Research/portfolio; not a medical device.

## Data flow
```
RGB fundus image
 └─ green channel
     ├─ CLAHE (clipLimit=2.0)        -> channel 0
     └─ Frangi vesselness            -> channel 1
         └─ pad to 608x608 (divisible by 32)
             └─ U-Net (scratch default | smp ResNet34)
                 └─ 1x1 conv -> sigmoid -> vessel probability
                     └─ FOV mask -> metrics / overlay / scores
```

## Components
| File | Role |
|---|---|
| `dataset.py` | DRIVE loading, CLAHE + Frangi, input caching, patch sampling, `build_splits` |
| `models.py` | `build_model()` selects `unet` or `smp_resnet34` |
| `unet.py` | From-scratch U-Net (Conv-BN-ReLU x2 blocks, MaxPool down, transposed-conv up, skips) |
| `losses.py` | `0.5*BCE + 0.5*Dice`; segmentation metrics |
| `train.py` | Patch-based training (64px, 8000 patches/epoch), Adam + cosine, flip aug, best-F1 checkpoint, per-epoch `_log.csv`, `--seed` |
| `evaluate.py` | FOV-masked F1 / sensitivity / specificity / AUC |
| `evaluate_stare.py` | Cross-dataset check on STARE (no retraining) |
| `explain.py` | Seg-Grad-CAM (sums FOV vessel logits, backprops to last decoder block) |
| `app.py` | FastAPI: `/segment`, `/segment.json`, `/explain`, `/health`, browser form at `/` |

## Serving outputs
- Overlay PNG (vessels in red), headers `X-Vessel-Coverage-Pct`, `X-Confidence-Pct`.
- Coverage %: share of retina marked vessel (README: healthy typically 8–13%).
- Confidence %: mean `max(p, 1-p)` in FOV, rescaled 0.5 -> 0%, 1.0 -> 100%.

## Design decisions
- Patch training because full-image training on 8 GB hit ~530 s/epoch then MemoryError.
- Scratch U-Net is default: it beat pretrained ResNet34 at every patch size and seed (see `MODEL_CARD.md`).
- Frangi dropped from the confidence formula (misleading ~47% agreement artifact).

## Risk view (ISO 14971-style, informal)
| Hazard | Control | Residual |
|---|---|---|
| Wrong mask read as clinical finding | Docs state research-only; overlay only | Not for diagnosis |
| Silent domain shift | STARE check shows F1 drop (see model card) | No drift monitoring |
| Over-/under-segmentation unnoticed | Coverage % outside ~8–13% is a hint | Heuristic only |

## Verification
`test_app.py`, `test_dataset_preprocessing.py`, `test_losses.py`, `test_models.py`; CI in `.github/workflows/ci.yml` (ruff pinned, tests, Docker build + smoke test).

## Claude / LLM components
None at runtime (see `CLAUDE.md`).
