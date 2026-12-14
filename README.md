# Foreground-Prior-Guided RT-DETR

**English** | [简体中文](README.zh-CN.md)

A research codebase for small-object detection in UAV aerial imagery, built on top of
[OWRT-DETR](https://github.com/mshauima/OWRT-DETR) and the Ultralytics RT-DETR implementation.

The detector takes the original RGB image together with an optional soft foreground-prior
mask produced by an upstream background-filtering module. The prior guides query selection
and multi-scale feature fusion while the full dense memory and the standard RT-DETR
training objective are preserved. Experiments are provided for two benchmarks:
**SeaDroneSee** and **TinyWOD**.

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

- **Two data pipelines**: SeaDroneSee (COCO annotations, 5 classes) and TinyWOD
  (YOLO annotations, 1 class: `target`).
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
├── run_focus.py                      End-to-end SeaDroneSee training entry point
├── run_focus_tinywod.py              End-to-end TinyWOD training entry point
├── run_experiment.py                 Train / evaluate / benchmark / compare engine
├── train_owrt.py                     OWRT-DETR baseline training wrapper
├── benchmark_owrt.py                 Latency and memory benchmark wrapper
├── test_sds.py                       SeaDroneSee validation and test-set inference
├── prepare_sds_data.py               SeaDroneSee COCO -> YOLO dataset builder
├── prepare_tinywod_data.py           TinyWOD YOLO dataset view builder
├── prepare_conf_prior.py             Background-filter txt -> soft prior masks
├── audit_focus_prior.py              Dataset integrity and prior coverage audit
├── incremental_train_new_dataset.py  Incremental fine-tuning on a VOC-format dataset
├── sds_data_exp.yaml                 SeaDroneSee config (raw priors)
├── sds_data_exp_recal.yaml           SeaDroneSee config (recalibrated priors)
├── dataset_baseline.yaml             TinyWOD config (no prior masks)
├── dataset_exp.yaml                  TinyWOD config (raw priors)
├── dataset_exp_recal.yaml            TinyWOD config (recalibrated priors)
├── ultralytics/                      Modified Ultralytics source tree
│   └── cfg/models/OWRT/
│       ├── Focus_A.yaml              Proposed model configuration
│       ├── Focus_A_original.yaml     Earlier Focus-A configuration
│       ├── Focus_A_capacity.yaml     Projection ablation configuration
│       ├── Focus_A_baseline.yaml     Baseline without prior masks
│       ├── Focus_B.yaml              Focus-B configuration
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
- Enough disk space for the prepared dataset views and prior masks (hard links are used
  where possible; the SeaDroneSee masks alone require roughly 5 GB)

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

The background-filter text files contain a small header (`# grid_w=...`,
`# grid_h=...`) followed by rows of `x y d0 d1 margin raw`. Soft prior masks are
generated automatically by `run_focus.py`. Outputs:

- `datasets/sds/` — images, YOLO labels and `manifest.json`
- `datasets/conf_prior_sds/masks/` — raw soft masks
- `datasets/conf_prior_sds/masks_recal/` — recalibrated masks
- `sds_data_exp_recal.yaml` — generated data configuration with relative paths

### TinyWOD (1 class: `target`)

Expected input layout (YOLO format):

```text
<TINYWOD_ROOT>/
├── images/
│   ├── train/*.jpg
│   ├── val/*.jpg
│   └── test/*.jpg
└── labels/
    ├── train/*.txt
    ├── val/*.txt
    └── test/*.txt

<TINYWOD_BG_OUT>/
├── AS（data）_train/*.txt
├── AS（data）_val/*.txt
└── AS（data）_test/*.txt
```

Default paths:

- `TINYWOD_ROOT` = `<project>/data/TinyWOD`
- `TINYWOD_BG_OUT` = `<project>/data/tinywod_bg_output`

```powershell
# Windows PowerShell
$env:TINYWOD_ROOT = "D:\data\TinyWOD"
$env:TINYWOD_BG_OUT = "D:\data\tinywod_bg_output"
```

```bash
# Linux / macOS
export TINYWOD_ROOT=/data/TinyWOD
export TINYWOD_BG_OUT=/data/tinywod_bg_output
```

> The `AS（data）_{split}` subdirectory names are produced by the upstream
> background-filter script and are used only as input folder names for both datasets.

Soft prior masks are generated automatically by `run_focus_tinywod.py`. Outputs:

- `datasets/tinywod/` — images, YOLO labels and `manifest.json`
- `datasets/conf_prior/masks/` — raw soft masks
- `datasets/conf_prior/masks_recal/` — recalibrated masks
- `dataset_exp_recal.yaml` — generated data configuration with relative paths

For manual preparation (the entry scripts do all of the following automatically):

```bash
python prepare_sds_data.py          # only builds datasets/sds
python prepare_tinywod_data.py      # only builds datasets/tinywod
python prepare_conf_prior.py        # builds raw masks into datasets/conf_prior_sds/masks
```

## Quick Start

### Run from PyCharm

1. Open this `Code` folder as a project.
2. Select the Python interpreter created in [Installation](#installation).
3. Set the dataset environment variables (or edit the constants at the top of the
   entry script).
4. Choose the entry point for your dataset and click **Run**:

| Dataset | Entry point | Config generated |
|---|---|---|
| SeaDroneSee | `run_focus.py` | `sds_data_exp_recal.yaml` (5 classes) |
| TinyWOD | `run_focus_tinywod.py` | `dataset_exp_recal.yaml` (1 class `target`) |

Each script prepares the dataset view, builds and recalibrates the prior masks, writes the
data YAML, and starts training. Each training run creates a new timestamped directory under
`runs/`.

> `run_focus.py` is the cleaned version of the original working script
> `run_focus_A - 副本.py` (SeaDroneSee pipeline).

### Run from a terminal

```bash
python run_focus.py            # SeaDroneSee
python run_focus_tinywod.py    # TinyWOD
```

Useful environment variables:

| Variable | Default | Description |
|---|---|---|
| `SDS_IMAGE_ROOT` | `data/SeaDroneSee` | SeaDroneSee image/annotation root |
| `SDS_BG_OUT` | `data/sds_bg_output` | SeaDroneSee background-filter output root |
| `TINYWOD_ROOT` | `data/TinyWOD` | TinyWOD image/label root |
| `TINYWOD_BG_OUT` | `data/tinywod_bg_output` | TinyWOD background-filter output root |
| `FOCUS_EPOCHS` | `150` | Epochs per run |
| `FOCUS_REPEATS` | `2` (SeaDroneSee) / `5` (TinyWOD) | Number of sequential runs |
| `FOCUS_DELAY_HOURS` | `0` | Optional delayed start |
| `FOCUS_RECAL_MODE` | `floor_pct` | Prior recalibration mode |
| `FOCUS_RECAL_PCT` | `99.0` | Percentile used for recalibration |

## Training and Evaluation

### Audit the dataset and priors

```bash
python audit_focus_prior.py --focus-yaml sds_data_exp_recal.yaml --strict   # SeaDroneSee
python audit_focus_prior.py --focus-yaml dataset_exp_recal.yaml --strict       # TinyWOD
```

Reports image/label/mask completeness, constant masks, prior coverage over all ground-truth
boxes and small-object boxes, and optional fairness checks against a baseline YAML.

### Train the proposed model

```bash
# SeaDroneSee
python run_experiment.py --action train --method fixed \
  --data sds_data_exp_recal.yaml --output runs/fixed_seed0 \
  --epochs 150 --batch 8 --workers 4 --device 0

# TinyWOD
python run_experiment.py --action train --method fixed \
  --data dataset_exp_recal.yaml --output runs/fixed_tinywod_seed0 \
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
# SeaDroneSee
python run_experiment.py --action compare \
  --data sds_data_exp_recal.yaml \
  --output runs/compare_v1 \
  --device 0 --epochs 150 --seeds 0 1 2 3 4 --resize stretch

# TinyWOD
python run_experiment.py --action compare \
  --data dataset_exp_recal.yaml \
  --output runs/compare_tinywod_v1 \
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

Use the same data YAML as the proposed model (mask fields are ignored for the `owrt`
method):

```bash
# SeaDroneSee
python train_owrt.py --data sds_data_exp_recal.yaml --output runs/owrt_seed0 --epochs 150 --device 0

# TinyWOD
python train_owrt.py --data dataset_exp_recal.yaml --output runs/owrt_tinywod_seed0 --epochs 150 --device 0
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
You are helping me set up and run the RT-DETR foreground-prior repository in this folder.
Follow the steps below carefully and report every command, result and error.

1. Inspect the repository first:
   - Read README.md, requirements.txt, run_focus.py, run_focus_tinywod.py,
     run_experiment.py and ultralytics/cfg/models/OWRT/Focus_A.yaml.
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

4. Choose the dataset and locate its files:
   - Ask me which dataset to use: SeaDroneSee or TinyWOD (or run both sequentially).
   - SeaDroneSee expects:
       SDS_IMAGE_ROOT containing annotations/instances_train.json,
         annotations/instances_val.json and images/{train,val,test};
       SDS_BG_OUT containing AS（data）_{train,val,test}/*.txt.
     Defaults: ./data/SeaDroneSee and ./data/sds_bg_output.
   - TinyWOD expects:
       TINYWOD_ROOT containing images/{train,val,test} and labels/{train,val,test};
       TINYWOD_BG_OUT containing AS（data）_{train,val,test}/*.txt.
     Defaults: ./data/TinyWOD and ./data/tinywod_bg_output.
   - Check whether the environment variables are set or the default directories exist.
     If the data is missing, ask me for the correct paths instead of creating fake data.
   - Set the corresponding environment variables for the current shell session.
   - The AS（data）_{split} folder names are only the output naming used by the upstream
     background-filter script; they are not a separate dataset.

5. Prepare and verify data:
   - SeaDroneSee:
       python -c "import run_focus; run_focus.prepare_data()"
       python audit_focus_prior.py --focus-yaml sds_data_exp_recal.yaml --strict
   - TinyWOD:
       python -c "import run_focus_tinywod; run_focus_tinywod.prepare_data()"
       python audit_focus_prior.py --focus-yaml dataset_exp_recal.yaml --strict
   - Report any missing images, labels or masks.

6. Smoke test (only if data is available):
   - Run a 1-epoch, small-batch training smoke test with a fresh output directory:
       SeaDroneSee:
         python run_experiment.py --action train --method fixed --data sds_data_exp_recal.yaml --output runs/smoke_fixed --epochs 1 --batch 2 --workers 0 --device 0
       TinyWOD:
         python run_experiment.py --action train --method fixed --data dataset_exp_recal.yaml --output runs/smoke_fixed_tinywod --epochs 1 --batch 2 --workers 0 --device 0
     Use --device cpu if no GPU is available. If the run fails, diagnose the error and
     propose a fix; do not delete logs.

7. Full run:
   - If the smoke test passes, run the full training entry for the chosen dataset:
       SeaDroneSee: python run_focus.py
       TinyWOD:     python run_focus_tinywod.py
     (or the run_experiment.py command documented in README.md with my chosen epochs).
   - Set FOCUS_EPOCHS and FOCUS_REPEATS first if I want a different budget.
   - After training, run validation/evaluation and benchmark commands from README.md.

8. Final report:
   - Summarize the environment, dataset paths, exact commands executed, output directories,
     validation metrics (mAP50-95, mAP50, APsmall), timing results and any unresolved
     issues. Never fabricate metrics or claim success without observing command output.
```

A Chinese version of this prompt is available in [README.zh-CN.md](README.zh-CN.md).

## Citation

This repository is modified from **OWRT-DETR**. Please cite the original OWRT-DETR paper
when using this code or the OWRT-DETR baseline. If you use the SeaDroneSee or TinyWOD
benchmarks, please also cite the corresponding dataset papers.

### OWRT-DETR (base repository)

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

### SeaDronesSee dataset

```bibtex
@inproceedings{varga2022seadronessee,
  author    = {Varga, Leon Amadeus and Kiefer, Benjamin and Messmer, Martin and Zell, Andreas},
  title     = {SeaDronesSee: A Maritime Benchmark for Detecting Humans in Open Water},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2022},
  pages     = {2260--2270}
}
```

L. A. Varga, B. Kiefer, M. Messmer et al., "SeaDronesSee: A maritime benchmark for
detecting humans in open water," in *Proc. IEEE/CVF Winter Conf. Appl. Comput. Vis.*, 2022,
pp. 2260–2270.

### TinyWOD dataset

```bibtex
@misc{xu2026tinywod,
  author        = {Xu, H. and Hou, C. and Wei, H. and others},
  title         = {A Tiny Object Detection Dataset for High-Altitude Open-Water Search and Rescue},
  year          = {2026},
  eprint        = {2611.22825},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

H. Xu, C. Hou, H. Wei et al., "A tiny object detection dataset for high-altitude open-water
search and rescue," *arXiv preprint* arXiv:2611.22825, 2026.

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
- The SeaDroneSee and TinyWOD dataset communities for providing the benchmarks.
