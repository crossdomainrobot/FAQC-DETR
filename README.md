# FAQC-DETR: Foreground Prior-Guided Asymmetric Query Competition

**English** | [简体中文](README.zh-CN.md)

A research codebase for small-object detection in UAV aerial imagery, built on top of
[OWRT-DETR](https://github.com/mshauima/OWRT-DETR) and the Ultralytics RT-DETR implementation.

The detector takes the original RGB image together with an optional soft foreground-prior
mask produced by an upstream background-filtering module. The prior guides query selection
and multi-scale feature fusion while the full dense memory and the standard RT-DETR
training objective are preserved.

> **Attribution.** This repository is a modified version of
> [OWRT-DETR](https://github.com/mshauima/OWRT-DETR). The original OWRT-DETR network,
> training recipe and repository structure are the basis of this work. If you use this
> code, please cite the OWRT-DETR paper (see [Citation](#citation)).

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Repository Structure](#repository-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Dataset Preparation](#dataset-preparation)
- [Quick Start](#quick-start)
- [Training and Evaluation](#training-and-evaluation)
- [Configuration Reference](#configuration-reference)
- [AI-Assisted Setup and Execution](#ai-assisted-setup-and-execution)
- [Citation](#citation)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Overview

Small objects in aerial imagery occupy few pixels and are frequently confused with
background clutter. This project extends OWRT-DETR with a lightweight foreground-prior
guidance path:

- The detection input remains the original RGB image; the foreground prior is an
  independent soft mask supplied through `mask_dir`.
- A lightweight neck combines finer lateral features (`FocusLateral`, `FocusFusion`),
  `RepC3` blocks and the small-object branch (`SPDConv`, `Threedstack`, `Soem`).
- The RT-DETR decoder keeps 300 queries, 6 decoder layers and independent per-layer value
  projections. Prior-guided query selection is controlled by the model YAML.
- The training engine uses a common protocol for all compared methods: AdamW,
  constant learning rate, stretch or letterbox resize, score initialization and
  reproducible dataset manifests.
- Validation reports AP, AP50, AP75 and COCO-style `APsmall` (boxes smaller than 32×32
  pixels in the original image).

No performance numbers are hard-coded in this repository; all metrics are produced by the
training, evaluation and benchmark scripts in your environment.

## Key Features

- **Two data pipelines**: SeaDroneSee (COCO annotations, 5 classes) and Airbus Ship
  (official RLE annotations, 1 class).
- **Soft foreground priors**: generation from background-filter text outputs, optional
  recalibration (`masks_recal`), pair verification and a pre-training coverage audit.
- **Controlled comparison**: `fixed`, `original`, `owrt` and `capacity` methods share the
  same engine, data manifest and evaluation protocol.
- **Benchmarking**: parameters, fused state size, dense-equivalent GFLOPs, validation
  latency/FPS and peak memory.
- **Portable configuration**: all data paths can be set with environment variables; no
  machine-specific absolute paths are required.
- **PyCharm friendly**: every top-level entry point can be run directly without arguments.

## Repository Structure

```text
Code/
├── README.md                         English documentation
├── README.zh-CN.md                   Chinese documentation
├── LICENSE                           AGPL-3.0 license
├── requirements.txt                  Python dependencies
├── result.xlsx                       Comparison results on TinyWOD and SeaDroneSee
├── run_focus_A.py                    End-to-end SeaDroneSee training entry point
├── run_experiment.py                 Train / evaluate / benchmark / compare engine
├── train_owrt.py                     OWRT-DETR baseline training wrapper
├── benchmark_owrt.py                 Latency and memory benchmark wrapper
├── test_sds.py                       Validation and test-set inference
├── prepare_sds_data.py               SeaDroneSee COCO -> YOLO dataset builder
├── prepare_conf_prior.py             Background-filter txt -> soft prior masks
├── prepare_owrt_data.py              Airbus / OWRT dataset builder
├── audit_focus_prior.py              Dataset integrity and prior coverage audit
├── incremental_train_new_dataset.py  Incremental fine-tuning on a VOC-format dataset
├── sds_data_exp.yaml                 SeaDroneSee config (raw priors)
├── sds_data_exp_recal.yaml           SeaDroneSee config (recalibrated priors)
├── owrt_data.yaml                    OWRT / Airbus dataset config
├── ultralytics/                      Modified Ultralytics source tree
│   └── cfg/models/OWRT/
│       ├── Focus_A.yaml              FAQC-DETR model configuration
│       ├── Focus_A_original.yaml     Earlier FAQC-DETR configuration
│       ├── Focus_A_capacity.yaml     Projection ablation configuration
│       ├── Focus_A_baseline.yaml     Baseline without prior masks
│       ├── Focus_B.yaml              Alternative FAQC-DETR configuration
│       ├── OWRT.yaml                 OWRT baseline network
│       └── OWRT_reference.yaml       OWRT reference configuration
└── video.mp4                         Demonstration video (optional)
```

Generated directories (not committed):

- `datasets/` — prepared images, labels and prior masks.
- `runs/` — training logs, checkpoints, validation metrics and timing reports.
- `data/` — default location for external input datasets.

## Requirements

- Python 3.10–3.12 (Python 3.11 recommended)
- PyTorch >= 2.0.1 and torchvision >= 0.15.2
- NVIDIA GPU with CUDA is recommended for training; CPU is supported for inference and
  small smoke tests
- About 20 GB of free disk space for the SeaDroneSee dataset view and prior masks
  (hard links are used where possible)

See `requirements.txt` for the complete Python package list.

## Installation

### 1. Create an environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

### 2. Install PyTorch

Install the PyTorch build matching your CUDA driver or CPU-only setup first. Example:

```bash
# CUDA 12.4
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# CPU only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### 3. Install the remaining packages

```bash
pip install -r requirements.txt
```

### 4. Verify the installation

```bash
python -c "import torch, torchvision, cv2, yaml, timm; print(torch.__version__, torch.cuda.is_available())"
python -c "from ultralytics import RTDETR; print('ultralytics import OK')"
```

## Dataset Preparation

All external data paths are configured through environment variables. Default locations are
shown below; adjust them to your machine.

### SeaDroneSee (5 classes)

Expected input layout:

```text
<SDS_IMAGE_ROOT>/
├── annotations/
│   ├── instances_train.json
│   └── instances_val.json
└── images/
    ├── train/*.jpg
    ├── val/*.jpg
    └── test/*.jpg

<SDS_BG_OUT>/
├── AS（data）_train/*.txt
├── AS（data）_val/*.txt
└── AS（data）_test/*.txt
```

Default paths:

- `SDS_IMAGE_ROOT` = `<project>/data/SeaDroneSee`
- `SDS_BG_OUT` = `<project>/data/sds_bg_output`

Environment variable examples:

```bash
# Windows PowerShell
$env:SDS_IMAGE_ROOT = "D:\data\SeaDroneSee"
$env:SDS_BG_OUT = "D:\data\sds_bg_output"

# Linux / macOS
export SDS_IMAGE_ROOT=/data/SeaDroneSee
export SDS_BG_OUT=/data/sds_bg_output
```

The prior text files contain a small header (`# grid_w=...`, `# grid_h=...`) followed by
rows of `x y d0 d1 margin raw`. The soft prior masks are generated automatically by
`run_focus_A.py`, or manually with:

```bash
python prepare_sds_data.py
python prepare_conf_prior.py
```

Outputs:

- `datasets/sds/` — images, YOLO labels and `manifest.json`
- `datasets/conf_prior_sds/masks/` — raw soft masks
- `datasets/conf_prior_sds/masks_recal/` — recalibrated masks
- `sds_data_exp_recal.yaml` — generated data configuration with relative paths

### Airbus Ship / OWRT baseline (1 class)

```text
<OWRT_ORIGINAL_IMAGES>/{train,val,test}/*.jpg
<OWRT_RESULTS2_ROOT>/AS（real）_{train,val,test}/*.jpg
<OWRT_GT_CSV>  (Airbus train_ship_segmentations_v2.csv)
```

Environment variables: `OWRT_ORIGINAL_IMAGES`, `OWRT_RESULTS2_ROOT`, `OWRT_GT_CSV`,
`OWRT_DATASET_OUT` (default `datasets/owrt`), `OWRT_MASK_COLOR_TOLERANCE` (default `8`).

```bash
python prepare_owrt_data.py
```

## Quick Start

### Run from PyCharm

1. Open this `Code` folder as a project.
2. Select the Python interpreter created in [Installation](#installation).
3. Set the dataset environment variables (or edit the constants at the top of
   `run_focus_A.py`).
4. Open `run_focus_A.py` and click **Run**.

The script prepares `datasets/sds`, builds and recalibrates the prior masks, writes
`sds_data_exp_recal.yaml`, and starts training. Each training run creates a new timestamped
directory under `runs/`.

### Run from a terminal

```bash
python run_focus_A.py
```

Useful environment variables:

| Variable | Default | Description |
|---|---|---|
| `SDS_IMAGE_ROOT` | `data/SeaDroneSee` | SeaDroneSee image/annotation root |
| `SDS_BG_OUT` | `data/sds_bg_output` | Background-filter text output root |
| `FOCUS_EPOCHS` | `150` | Epochs per run |
| `FOCUS_REPEATS` | `2` | Number of sequential runs |
| `FOCUS_DELAY_HOURS` | `0` | Optional delayed start |
| `FOCUS_RECAL_MODE` | `floor_pct` | Prior recalibration mode |
| `FOCUS_RECAL_PCT` | `99.0` | Percentile used for recalibration |

## Training and Evaluation

### Audit the dataset and priors

```bash
python audit_focus_prior.py --focus-yaml sds_data_exp_recal.yaml --strict
```

Reports image/label/mask completeness, constant masks, prior coverage over all ground-truth
boxes and small-object boxes, and optional fairness checks against a baseline YAML.

### Train FAQC-DETR

```bash
python run_experiment.py --action train --method fixed \
  --data sds_data_exp_recal.yaml --output runs/fixed_seed0 \
  --epochs 150 --batch 8 --workers 4 --device 0
```

`--output` must not already exist. Use `--device cpu` if no GPU is available.

### Evaluate a checkpoint

```bash
python run_experiment.py --action evaluate --method fixed \
  --data sds_data_exp_recal.yaml \
  --checkpoint runs/fixed_seed0/weights/last.pt \
  --split val --device 0 --output runs/fixed_seed0_val
```

`--split` accepts `val` or `test`.

### Validate and predict on SeaDroneSee

```bash
python test_sds.py
```

This evaluates the newest `runs/*/weights/best.pt` on the validation split and writes test
predictions to `runs/sds_test/predict/labels/*.txt`.

### Compare methods

```bash
python run_experiment.py --action compare \
  --data sds_data_exp_recal.yaml \
  --output runs/compare_v1 \
  --device 0 --epochs 150 --seeds 0 1 2 3 4 --resize stretch
```

Available methods: `fixed`, `original`, `owrt`, `capacity`. Add `--amp` for mixed-precision
training, or `--resize letterbox` for letterbox resizing. All runs finish before test
evaluation and benchmarking.

### Benchmark latency and memory

```bash
python benchmark_owrt.py --method fixed \
  --data sds_data_exp_recal.yaml \
  --checkpoint runs/fixed_seed0/weights/last.pt \
  --output runs/fixed_timing --device 0 --warmup 5 --runs 20
```

### Train the OWRT-DETR baseline

```bash
python train_owrt.py --data owrt_data.yaml --output runs/owrt_seed0 --epochs 150 --device 0
```

### Incremental fine-tuning on a VOC-format dataset

Set `BASE_WEIGHTS` (or `BASE_RUN_DIR`), `INCREMENTAL_DATA_ROOT`, and optionally
`INCREMENTAL_OUTPUT_ROOT`; then run:

```bash
python incremental_train_new_dataset.py
```

## Configuration Reference

### Data YAML

| Key | Description |
|---|---|
| `path` | Dataset root, relative to the YAML file or absolute |
| `train`, `val`, `test` | Split directories, relative to `path` |
| `nc`, `names` | Number of classes and class names |
| `mask_dir` | Paired prior mask directory, relative to `path` or absolute |
| `mask_suffix` | Mask filename suffix (default `.png`) |
| `mask_required` | Fail if a paired mask is missing |
| `mask_from_image` | Derive a mask from the image itself (no external prior) |
| `mask_fill_bgr`, `mask_color_tolerance` | Fill color used when converting red-filled images |

### Model YAML

Main options in `ultralytics/cfg/models/OWRT/Focus_A.yaml`:

| Key | Description |
|---|---|
| `mask_enabled` | Use paired foreground priors |
| `mask_topk` | Number of prior tokens considered in attention |
| `prior_fusion_mode` | `competitive`, `residual` or `legacy` query guidance |
| `prior_query_gain` | Strength of the prior bias in query selection |
| `prior_value_mode` | `none`, `contrast` or `residual` value weighting |
| `fgn_enabled` | Foreground-guided neck gating |
| `decoder_value_projection` | `independent` or `shared` decoder value projections |
| `box_precision_fp32` | Compute box regression geometry in FP32 |

## AI-Assisted Setup and Execution

You can copy the prompt below into an AI coding assistant (Claude Code, Cursor, GitHub
Copilot Chat, PyCharm AI Assistant, etc.) that has access to this repository. It guides the
assistant to configure the environment, locate the data and run the project end to end.

```text
You are helping me set up and run the FAQC-DETR repository in this folder.
Follow the steps below carefully and report every command, result and error.

1. Inspect the repository first:
   - Read README.md, requirements.txt, run_focus_A.py, run_experiment.py and
     ultralytics/cfg/models/OWRT/Focus_A.yaml.
   - Do not modify model code, YAML model definitions or existing results unless I ask.

2. Check the system:
   - Report the OS, Python version (prefer 3.10-3.12), available disk space, and whether
     nvidia-smi and CUDA are available.
   - If Python is missing or too old, tell me how to install it; do not silently download
     large files.

3. Configure the Python environment:
   - Create a virtual environment named .venv in the repository root.
   - Activate it and install PyTorch first:
       * If CUDA is available, install a matching torch/torchvision build from
         https://download.pytorch.org/whl/ (choose the correct cuXX wheel).
       * Otherwise install the CPU build.
   - Install the remaining dependencies with: pip install -r requirements.txt
   - Verify with:
       python -c "import torch, torchvision, cv2, yaml, timm; print(torch.__version__, torch.cuda.is_available())"
       python -c "from ultralytics import RTDETR; print('ultralytics import OK')"

4. Locate the dataset:
   - SeaDroneSee expects SDS_IMAGE_ROOT (containing annotations/instances_train.json,
     annotations/instances_val.json and images/{train,val,test}) and SDS_BG_OUT
     (containing AS（data）_{train,val,test}/*.txt).
   - Default locations are ./data/SeaDroneSee and ./data/sds_bg_output.
   - Check whether the environment variables are set or the default directories exist.
     If the data is missing, ask me for the correct paths instead of creating fake data.
   - Set SDS_IMAGE_ROOT and SDS_BG_OUT for the current shell session.

5. Prepare and verify data:
   - Prepare datasets/sds, build and recalibrate the prior masks, and write
     sds_data_exp_recal.yaml with:
       python -c "import run_focus_A; run_focus_A.prepare_data()"
   - Run the audit:
       python audit_focus_prior.py --focus-yaml sds_data_exp_recal.yaml --strict
     Report any missing images, labels or masks.

6. Smoke test (only if data is available):
   - Run a 1-epoch, small-batch training smoke test with a fresh output directory:
       python run_experiment.py --action train --method fixed --data sds_data_exp_recal.yaml --output runs/smoke_fixed --epochs 1 --batch 2 --workers 0 --device 0
     Use --device cpu if no GPU is available. If the run fails, diagnose the error and
     propose a fix; do not delete logs.

7. Full run:
   - If the smoke test passes, run the full training command:
       python run_focus_A.py
     (or the run_experiment.py command documented in README.md with my chosen epochs).
   - After training, run validation/evaluation and benchmark commands from README.md.

8. Final report:
   - Summarize the environment, dataset paths, exact commands executed, output directories,
     validation metrics (mAP50-95, mAP50, APsmall), timing results and any unresolved
     issues. Never fabricate metrics or claim success without observing command output.
```

A Chinese version of this prompt is available in [README.zh-CN.md](README.zh-CN.md).

## Citation

This repository is modified from **OWRT-DETR**. Please cite the original paper when using
this code or the OWRT-DETR baseline:

```bibtex
@ARTICLE{ma2025owrtdetr,
  author  = {Ma, Shuai and Zhang, Yihong and Peng, Ling and Sun, Chen and Ding, Baolong and Zhu, Yongdong},
  title   = {OWRT-DETR: A Novel Real-Time Transformer Network for Small-Object Detection in Open-Water Search and Rescue From UAV Aerial Imagery},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2025},
  volume  = {63},
  pages   = {1--13},
  doi     = {10.1109/TGRS.2025.3560928}
}
```

- Paper DOI: [10.1109/TGRS.2025.3560928](https://doi.org/10.1109/TGRS.2025.3560928)
- Original repository: <https://github.com/mshauima/OWRT-DETR>

If you build on this modified repository, please also reference the derivative work and
cite the OWRT-DETR paper above.

## License

This project is distributed under the **GNU Affero General Public License v3.0
(AGPL-3.0)**, inherited from the Ultralytics source tree used by OWRT-DETR. See
[`LICENSE`](LICENSE) for the full text.

## Acknowledgements

- [OWRT-DETR](https://github.com/mshauima/OWRT-DETR) for the original network and training
  recipe.
- [Ultralytics](https://github.com/ultralytics/ultralytics) for the RT-DETR implementation
  and training framework.
- The SeaDroneSee and Airbus Ship dataset communities.
