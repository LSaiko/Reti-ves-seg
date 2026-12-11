# Changelog — Reti-ves-seg

Newest first; dates from git history.

## Unreleased (branch `docs/claude-docs-and-model-cards`)
- Docs: add CI status, Python version and license badges to the top of `README.md`.
- Docs: add `CLAUDE.md`, `overview_architecture.md`, `MODEL_CARD.md`, this changelog.

## 2026-09-13
- Multi-seed robustness and cross-dataset (STARE) generalization added to `WRITEUP.md`; real training-curve plot.
- CI: Docker build + smoke-test job.

## 2026-09-12
- Seg-Grad-CAM explainability (`explain.py`, `/explain`), negative-result write-up, Docker deploy, CI; ruff pinned.

## 2026-06-11
- Frangi channel + smp ResNet34 U-Net; scratch U-Net made default after patch-size experiments.
- Engineering failure log in README; GitHub Pages preview assets.
- Initial release: CLAHE U-Net + FastAPI.
