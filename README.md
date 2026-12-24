# FAQC-DETR: Foreground Prior-Guided Asymmetric Query Competition

**English** | [简体中文](README.zh-CN.md)

Research code for small-object detection in UAV aerial imagery, built on
[OWRT-DETR](https://github.com/mshauima/OWRT-DETR) and the Ultralytics RT-DETR implementation.

The detector takes the original RGB image together with an optional soft foreground-prior
mask produced by an upstream background-filtering module. The prior guides query selection
and multi-scale feature fusion while the full dense memory and the standard RT-DETR
training objective are preserved.

Experiments are conducted on **SeaDroneSee** and **TinyWOD**. The comparison results on the
two datasets are stored in [`result.xlsx`](result.xlsx).

> **Attribution.** This repository is a modified version of
> [OWRT-DETR](https://github.com/mshauima/OWRT-DETR). The original OWRT-DETR network,
> training recipe and repository structure are the basis of this work. If you use this
> code, please cite the OWRT-DETR paper (see [Citation](#citation)).

---

## Contents

- [Overview](#overview)
- [Datasets](#datasets)
- [Repository files](#repository-files)
- [Requirements](#requirements)
- [Installation](#installation)
- [SeaDroneSee data preparation](#seadronesee-data-preparation)
- [Quick start](#quick-start)
- [Training and evaluation](#training-and-evaluation)
- [Configuration](#configuration)
- [AI-Assisted Setup and Execution](#ai-assisted-setup-and-execution)
- [Citation](#citation)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Overview

- The detection input is the original RGB image; the foreground prior is an independent
  soft mask supplied through `mask_dir`.
- The lightweight neck combines `FocusLateral`, `FocusFusion`, `RepC3` and a small-object
  branch (`SPDConv`, `Threedstack`, `Soem`).
- The decoder uses 300 queries and 6 layers with independent per-layer value projections
  (`decoder_value_projection: independent`).
- Query selection uses the competitive prior mode (`prior_fusion_mode: competitive`).
- All compared methods share one training protocol: AdamW, constant learning rate,
  stretch or letterbox resize, no pretrained weights, mosaic and mixup disabled.
- Validation reports precision, recall, mAP50, mAP50-95 and COCO-style
  `mAP50-95-small` (boxes smaller than 32×32 pixels in the original image).

## Datasets

### SeaDroneSee

- 5 classes: `swimmer`, `boat`, `jetski`, `life_saving_appliances`, `buoy`.
- COCO annotations: `instances_train.json` and `instances_val.json`.
- Soft foreground priors are generated from the text outputs of the upstream
  background-filtering module.

### TinyWOD

- The second dataset used in the comparison; its results are included in `result.xlsx`.

`result.xlsx` records precision, recall, mAP50, mAP50-95 and mAP50-95-small for both
TinyWOD and SeaDroneSee.

## Repository files

```text
Code/
├── README.md
├── README.zh-CN.md
├── LICENSE
├── requirements.txt
├── result.xlsx
├── video.mp4
├── run_focus.py
├── run_experiment.py
├── train_owrt.py
├── benchmark_owrt.py
├── test_sds.py
├── prepare_sds_data.py
├── prepare_conf_prior.py
├── prepare_owrt_data.py
├── audit_focus_prior.py
├── incremental_train_new_dataset.py
├── sds_data_exp.yaml
├── sds_data_exp_recal.yaml
├── owrt_data.yaml
└── ultralytics/
```

`datasets/` and `runs/` are created at runtime. External input datasets are read from
`data/` unless the corresponding environment variables are set.

## Requirements

- Python 3.10–3.12 (Python 3.11 recommended)
- PyTorch >= 2.0.1 and torchvision >= 0.15.2
- NVIDIA GPU with CUDA is recommended for training; CPU is supported for inference and
  small smoke tests
- Sufficient disk space for the SeaDroneSee dataset view and the prior masks (images are
  hard-linked where possible)

See `requirements.txt` for the complete package list.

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

## SeaDroneSee data preparation

Input layout:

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

`SDS_BG_OUT` is the output root of the upstream background filter for SeaDroneSee; each
txt file stores the foreground candidates of one image. Default paths:

- `SDS_IMAGE_ROOT` = `<project>/data/SeaDroneSee`
- `SDS_BG_OUT` = `<project>/data/sds_bg_output`

Environment variable examples:

```powershell
# Windows PowerShell
$env:SDS_IMAGE_ROOT = "D:\data\SeaDroneSee"
$env:SDS_BG_OUT = "D:\data\sds_bg_output"
```

```bash
# Linux / macOS
export SDS_IMAGE_ROOT=/data/SeaDroneSee
export SDS_BG_OUT=/data/sds_bg_output
```

Each txt file starts with `# image_w=`, `# image_h=`, `# grid_w=`, `# grid_h=` header
lines, followed by rows of `x y d0 d1 margin raw`.

The prior masks are generated automatically by `run_focus.py`, or manually with:

```bash
python prepare_sds_data.py
python prepare_conf_prior.py
```

Outputs:

- `datasets/sds/` — images, YOLO labels and `manifest.json`
- `datasets/conf_prior_sds/masks/` — raw soft masks
- `datasets/conf_prior_sds/masks_recal/` — recalibrated masks, written by `run_focus.py`
- `sds_data_exp_recal.yaml` — data configuration written by `run_focus.py`

## Quick start

### Run from PyCharm

1. Open the repository root as a project.
2. Select the Python interpreter created in [Installation](#installation).
3. Set the dataset environment variables, or edit the constants at the top of `run_focus.py`.
4. Open `run_focus.py` and click **Run**.

`run_focus.py` builds `datasets/sds`, builds and recalibrates the prior masks, verifies
image–mask pairs, writes `sds_data_exp_recal.yaml` and then trains the `fixed` method
`FOCUS_REPEATS` times with `FOCUS_EPOCHS` epochs each. Each run creates a new timestamped
directory under `runs/`.

### Run from a terminal

```bash
python run_focus.py
```

Additional arguments are passed through to `run_experiment.py`, for example:

```bash
python run_focus.py --device 0 --batch 8 --workers 4
```

Environment variables:

| Variable | Default | Description |
|---|---|---|
| `SDS_IMAGE_ROOT` | `data/SeaDroneSee` | SeaDroneSee image and annotation root |
| `SDS_BG_OUT` | `data/sds_bg_output` | Background-filter text output root |
| `FOCUS_EPOCHS` | `150` | Epochs per run |
| `FOCUS_REPEATS` | `2` | Number of sequential runs |
| `FOCUS_DELAY_HOURS` | `0` | Delayed start in hours |
| `FOCUS_RECAL_MODE` | `floor_pct` | Prior recalibration mode (`floor_pct`, `floor`, `none`) |
| `FOCUS_RECAL_PCT` | `99.0` | Percentile used for recalibration |

## Training and evaluation

### Audit the dataset and priors

```bash
python audit_focus_prior.py --focus-yaml sds_data_exp_recal.yaml --strict
```

Checks image, label and mask completeness, constant masks, and prior coverage of all
ground-truth boxes and small-object boxes. The report is written to
`runs/prior_audit.json`. Add `--owt-yaml <data.yaml>` to compare images and labels with a
baseline data configuration.

### Train FAQC-DETR

```bash
python run_experiment.py --action train --method fixed \
  --data sds_data_exp_recal.yaml --output runs/fixed_seed0 \
  --epochs 150 --batch 8 --workers 4 --device 0
```

`--output` must not exist. Use `--device cpu` if no GPU is available. Available methods:
`fixed`, `original`, `capacity`, `owrt`. Add `--resize letterbox` for letterbox resizing or
`--amp` for mixed precision.

### Evaluate a checkpoint

```bash
python run_experiment.py --action evaluate --method fixed \
  --data sds_data_exp_recal.yaml \
  --checkpoint runs/fixed_seed0/weights/last.pt \
  --split val --device 0 --output runs/fixed_seed0_val
```

`--split` accepts `val` or `test` (default `test`). Metrics are written to `metrics.json`
in the output directory.

### Validate and predict on SeaDroneSee

```bash
python test_sds.py
```

Evaluates the newest `runs/*/weights/best.pt` on the validation split and writes test
predictions to `runs/sds_test/predict/labels/*.txt`.

### Compare methods

```bash
python run_experiment.py --action compare \
  --data sds_data_exp_recal.yaml \
  --output runs/compare_v1 \
  --device 0 --epochs 150 --seeds 0 1 2 3 4 --resize stretch
```

The default method list is `owrt original fixed capacity`; `owrt`, `original` and `fixed`
must be included for the summary. All training runs finish before test evaluation and
benchmarking; the summary is written to `summary.json` and `full_validation_curves.png`.

### Benchmark latency and memory

```bash
python benchmark_owrt.py --method fixed \
  --data sds_data_exp_recal.yaml \
  --checkpoint runs/fixed_seed0/weights/last.pt \
  --output runs/fixed_timing --device 0 --warmup 5 --runs 20
```

Writes `timing.json` with parameter count, fused state size, latency samples and summary
statistics, and peak memory.

### Train the OWRT-DETR baseline

```bash
python train_owrt.py --data sds_data_exp_recal.yaml \
  --output runs/owrt_seed0 --epochs 150 --device 0
```

### Incremental fine-tuning on a VOC-format dataset

Set `BASE_WEIGHTS` (or `BASE_RUN_DIR`), `INCREMENTAL_DATA_ROOT` and, optionally,
`INCREMENTAL_OUTPUT_ROOT`, then run:

```bash
python incremental_train_new_dataset.py
```

## Configuration

### Methods

| `--method` | Model YAML |
|---|---|
| `fixed` | `ultralytics/cfg/models/OWRT/Focus_A.yaml` |
| `original` | `ultralytics/cfg/models/OWRT/Focus_A_original.yaml` |
| `capacity` | `ultralytics/cfg/models/OWRT/Focus_A_capacity.yaml` |
| `owrt` | `ultralytics/cfg/models/OWRT/OWRT_reference.yaml` |

`Focus_A_baseline.yaml`, `Focus_B.yaml` and `OWRT.yaml` are also in
`ultralytics/cfg/models/OWRT/`.

### Data YAML

| Key | Description |
|---|---|
| `path` | Dataset root, relative to the YAML file or absolute |
| `train`, `val`, `test` | Split directories, relative to `path` |
| `nc`, `names` | Number of classes and class names |
| `mask_dir` | Paired prior mask directory, relative to `path` or absolute |
| `mask_suffix` | Mask filename suffix (default `.png`) |
| `mask_required` | Raise an error if a paired mask is missing |
| `mask_from_image` | Derive the mask from the image itself instead of an external prior |
| `mask_fill_bgr`, `mask_color_tolerance` | Fill color (BGR) and tolerance used when deriving masks from filled images |

### Model YAML

Main options in `ultralytics/cfg/models/OWRT/Focus_A.yaml`:

| Key | Value | Description |
|---|---|---|
| `mask_enabled` | `true` | Use paired foreground priors |
| `mask_topk` | `128` | Number of non-foreground context tokens retained with the prior tokens |
| `prior_fusion_mode` | `competitive` | Query-selection guidance: `competitive`, `residual` or `legacy` |
| `prior_query_gain` | `0.25` | Strength of the prior bias in query selection |
| `prior_value_mode` | `none` | Value weighting: `none`, `contrast` or `residual` |
| `prior_value_gain`, `prior_value_min`, `prior_value_max` | `0.35`, `0.75`, `1.25` | Value weighting range |
| `bg_value_weight` | `0.25` | Value weight of background context tokens |
| `prior_dropout` | `0.1` | Probability of dropping the prior for a sample during training |
| `fg_loss_lambda` | `0.0` | Weight of the foreground-prior-guided classification query weighting (0 disables it) |
| `fgn_enabled` | `false` | Foreground-guided neck gates |
| `decoder_value_projection` | `independent` | Decoder value projection: `independent` or `shared` |
| `box_precision_fp32` | `true` | Compute box regression geometry in FP32 |

## AI-Assisted Setup and Execution

You can copy the prompt below into an AI coding assistant (Claude Code, Cursor, GitHub
Copilot Chat, PyCharm AI Assistant, etc.) that has access to this repository. It guides the
assistant to configure the environment, locate the data and run the project end to end.

```text
You are helping me set up and run the FAQC-DETR repository in this folder.
Follow the steps below carefully and report every command, result and error.

1. Inspect the repository first:
   - Read README.md, requirements.txt, run_focus.py, run_experiment.py and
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
       python -c "import run_focus; run_focus.prepare_data()"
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
       python run_focus.py
     (or the run_experiment.py command documented in README.md with my chosen epochs).
   - After training, run validation/evaluation and benchmark commands from README.md.

8. Final report:
   - Summarize the environment, dataset paths, exact commands executed, output directories,
     validation metrics (mAP50-95, mAP50, mAP50-95-small), timing results and any
     unresolved issues. Never fabricate metrics or claim success without observing
     command output.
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
- The SeaDroneSee and TinyWOD dataset communities.
