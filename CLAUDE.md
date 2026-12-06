# CLAUDE.md — Reti-ves-seg

Retinal vessel segmentation on DRIVE: 2-channel (CLAHE green + Frangi) input, from-scratch U-Net (default) or smp ResNet34 U-Net, served by FastAPI. See `README.md`, `WRITEUP.md`, `overview_architecture.md`, `MODEL_CARD.md`.

## Claude role
**Reviewer / maintainer only.** This repo has **no runtime Claude call**: no Anthropic API, no Synthesizer in the serving path. Claude assists development: reading code, running tests, updating docs.
- NEVER: change a reported metric without re-running `evaluate.py` and recording the command and checkpoint.
- NEVER: invent numbers. Unknown values are written `TODO`.
- NEVER: commit `checkpoints/*.pth`, `DRIVE/` or STARE data.
- NEVER: describe this project as a medical device or as cleared/approved (README states it is research/portfolio).

## Confidence
The service reports **vessel coverage %** and **confidence %** (mean `max(p, 1-p)` inside the FOV). These are image-level goodness scores, not a HIGH/AMBIGUOUS/LOW router. A three-band scheme (HIGH >= 0.80, AMBIGUOUS 0.55–0.79, LOW < 0.55) is **not implemented here**; if added, put the thresholds in config and document them in `overview_architecture.md`.

## Commands
```
pytest                       # test_*.py in repo root
ruff check .                 # pinned in CI
python train.py --arch unet --epochs 120 --lr 1e-3 --patch-size 64 --patches-per-epoch 8000 --batch-size 16
python evaluate.py --checkpoint checkpoints/model_drive.pth
uvicorn app:app --port 8000
```

## Conventions
- Metrics are FOV-masked (matches published DRIVE reporting).
- Fixed split: 16 train / 4 val, `build_splits` seed 42. Val is tiny; say so when quoting numbers.
- Always keep best-validation-F1 checkpoint (both architectures degrade after peak).
- Windows: launch training from native PowerShell (see README engineering log); RTX 5060 needs the `cu128` torch wheel.
- Palette for any charts/UI: `#22d3ee`, `#f97316`, `#94a3b8`.

## Regulatory language (IEC 62304 / ISO 14971)
Research/portfolio code. It is not claimed compliant. Documentation may use lifecycle and risk vocabulary (architecture, verification evidence, hazards, controls) to show design awareness only.

## Ponytail rule
Laziest senior dev: skip it, then stdlib, then platform native, then installed dep, then one line. Flag deviations with `# PONYTAIL-DEVIATION: <reason>`.
