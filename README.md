# BrandScene Studio

BrandScene Studio is an agentic product-ad generation pipeline built around
FLUX.1-dev. It separates scene generation, identity-preserving product
composition, deterministic typography, and quality control so that each stage
can be inspected and retried independently.

## Architecture

```text
Product image + campaign brief
  -> structured layout planning
  -> empty background generation
  -> identity-safe product harmonization
  -> deterministic text rendering
  -> OCR / visual / aesthetic / fusion QA
  -> targeted retry or final artifact package
```

The graph executor routes failures to the responsible stage:

- layout or invalid bbox -> layout repair
- background clutter -> background regeneration
- edge, lighting, support, or shadow issue -> fusion retry
- OCR or text contrast issue -> text rerender

## Highlights

- **Structured controllability:** a typed scene schema controls the product
  bbox, text-safe area, camera view, style, and placement mode.
- **Local FLUX backend:** supports subprocess, persistent-model, chunked, and
  cached background generation without asking the diffusion model to render
  product logos or poster text.
- **Identity-safe fusion:** alpha cleanup, edge decontamination, bounded local
  LAB harmonization, support-surface estimation, contact shadows, and
  confidence-gated cast shadows preserve the source product and packaging.
- **Quality loop:** OCR, visual QA, aesthetic QA, fusion QA, structured agent
  traces, failure routing, and stage-local retries.
- **Constraint-driven decisions:** each scene emits a fixed generation spec and
  owned commitments. Product identity and exact copy are hard gates, so an
  aesthetic score cannot hide a correctness failure.
- **Safe retries:** best-so-far selection accepts only strict improvements in
  hard failures, high-severity failures, then aesthetic score; ties and
  regressions roll back automatically.
- **Batch evaluation:** accepts a single product, an image directory, or a
  manifest and can evaluate product x style x advertising-category matrices.
- **Optional backends:** OpenAI layout/image tools, VLM QA, and PowerPaint edge
  refinement are configuration-gated and are not required for the offline path.

## Repository Layout

```text
brandscene/    Core pipeline, graph routing, image backends, fusion, and QA
scripts/       CLI runners, batch scheduling, evaluation, and calibration
configs/       Portable default configuration
tests/         Deterministic unit and routing tests
app.py         Gradio interface
```

Model checkpoints, product datasets, generated images, experiment logs, and
machine-specific configuration are intentionally excluded from this repository.

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick Start

The mock background backend exercises the complete graph without a GPU, API
key, or model checkpoint. Provide your own transparent PNG product image:

```bash
python scripts/run_showcase_matrix.py \
  --custom-product-image /path/to/product.png \
  --custom-product-name "Product" \
  --custom-campaign-prompt "Clean premium launch campaign" \
  --style premium \
  --ad-category clean_studio \
  --background-backend mock \
  --agent-mode graph \
  --fusion-backend harmonize \
  --enable-fusion-qa \
  --limit 1
```

Artifacts are written to `outputs/runs` by default.

## Local FLUX

Point the pipeline at a local FLUX checkout and Hugging Face cache:

```bash
export FLUX_REPO=/path/to/flux
export FLUX_PYTHON=/path/to/python
export HF_HUB_CACHE=/path/to/huggingface/hub
export BRANDSCENE_FONT_PATH=/path/to/font.ttf

python scripts/run_showcase_matrix.py \
  --custom-product-image /path/to/product.png \
  --custom-product-name "Product" \
  --custom-campaign-prompt "Premium product campaign" \
  --style premium \
  --ad-category clean_studio \
  --background-backend local_flux \
  --flux-size 512 \
  --flux-steps 30 \
  --flux-offload \
  --flux-execution-mode persistent \
  --agent-mode graph \
  --fusion-backend harmonize \
  --enable-fusion-qa
```

For long matrices, `scripts/run_showcase_chunks.py` restarts a persistent FLUX
process between small chunks and supports resumable execution.

## Optional PowerPaint Refinement

PowerPaint only edits the product boundary and contact region; the opaque product
core is restored after refinement.

```bash
export POWERPAINT_PYTHON=/path/to/powerpaint/python
export POWERPAINT_REPO=/path/to/PowerPaint
export POWERPAINT_CHECKPOINT=/path/to/powerpaint/checkpoint
```

Enable it with `--fusion-refine-backend powerpaint` and
`--fusion-refine-policy on_fail` after calibrating Fusion QA thresholds.

## Fusion Human Review

Freeze an existing 50-case evaluation, then launch the randomized internal
A/B review UI:

```bash
python scripts/archive_fusion_eval.py \
  --source /path/to/fusion_eval_run \
  --destination /path/to/frozen_eval

python scripts/backfill_fusion_eval_commitments.py \
  --eval-root /path/to/frozen_eval

python scripts/run_fusion_labeler.py \
  --eval-root /path/to/frozen_eval \
  --port 7861
```

After all labels are complete, calibrate only diagnostic proxies that meet the
out-of-fold precision and recall gates:

```bash
python scripts/calibrate_fusion_qa.py \
  --labels /path/to/frozen_eval/human_labels.json \
  --output configs/fusion_qa_thresholds.json \
  --metrics-output /path/to/frozen_eval/evaluation_oof_metrics.json

python scripts/check_fusion_acceptance.py \
  --eval-root /path/to/frozen_eval \
  --output /path/to/frozen_eval/fusion_acceptance_report.json
```

Metrics with fewer than eight positive or eight negative labels, insufficient
variation, or weak OOF performance remain report-only.

The 200-case regression command requires a passing acceptance report and reuses
existing backgrounds; it does not invoke FLUX:

```bash
python scripts/run_fusion_v2_eval.py \
  --all-200 \
  --runs-root /path/to/existing/runs \
  --product-manifest /path/to/products.json \
  --thresholds configs/fusion_qa_thresholds.json \
  --acceptance-report /path/to/frozen_eval/fusion_acceptance_report.json \
  --powerpaint-policy on_fail \
  --output-root /path/to/fusion_200_regression
```

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests cover graph routing, calibration behavior, identity-safe masks,
support detection determinism, confidence-gated shadows, and optional-backend
fallbacks.

## Output Contract

Each run records inspectable artifacts such as:

```text
input.json
layout.json
background.png
bbox_overlay.png
product_composite.png
final_poster.png
fusion_report.json
fusion_qa.json
generation_spec.json
commitments.json
best_candidate.json
visual_qa.json
aesthetic_qa.json
agent_trace.json
run_summary.json
```

Fusion QA remains in report-only mode until thresholds are calibrated from
human labels; uncalibrated scores do not trigger generative refinement.
