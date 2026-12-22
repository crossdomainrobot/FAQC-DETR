# FAQC-DETR: Foreground Prior-Guided Asymmetric Query Competition

[English](README.md) | **简体中文**

面向无人机航拍图像小目标检测的研究代码，基于
[OWRT-DETR](https://github.com/mshauima/OWRT-DETR) 以及 Ultralytics 的 RT-DETR 实现修改而来。

检测器接收原始 RGB 图像以及上游背景过滤模块生成的可选软前景先验掩码。先验用于引导
query 选择和跨尺度特征融合，同时保留完整的 dense memory 与标准 RT-DETR 训练目标。

> **来源说明。** 本仓库是在 [OWRT-DETR](https://github.com/mshauima/OWRT-DETR) 基础上的
> 修改版本。原始 OWRT-DETR 的网络结构、训练配方和仓库组织是本研究工作的基础。使用本代码
> 时请引用 OWRT-DETR 原论文（见[引用](#引用)）。

---

## 目录

- [项目简介](#项目简介)
- [主要特性](#主要特性)
- [仓库结构](#仓库结构)
- [环境要求](#环境要求)
- [安装步骤](#安装步骤)
- [数据准备](#数据准备)
- [快速开始](#快速开始)
- [训练与评估](#训练与评估)
- [配置说明](#配置说明)
- [AI 辅助配置与运行](#ai-辅助配置与运行)
- [引用](#引用)
- [许可证](#许可证)
- [致谢](#致谢)

---

## 项目简介

航拍图像中的小目标像素面积小、易与背景混淆。本项目在 OWRT-DETR 基础上引入轻量级的
前景先验引导路径：

- 检测输入仍为原始 RGB 图像；前景先验是通过 `mask_dir` 独立提供的软掩码。
- 轻量 neck 结合细粒度横向特征（`FocusLateral`、`FocusFusion`）、`RepC3` 模块以及
  小目标分支（`SPDConv`、`Threedstack`、`Soem`）。
- RT-DETR decoder 保留 300 个 query、6 层 decoder 和逐层独立的 value 投影；
  先验引导的 query 选择方式由模型 YAML 控制。
- 所有对比方法共享同一套训练协议：AdamW、恒定学习率、stretch 或 letterbox 缩放、
  统一分数初始化以及可复现的数据集 manifest。
- 验证阶段报告 AP、AP50、AP75 以及 COCO 风格的 `APsmall`（原图中面积小于 32×32 像素的
  目标框）。

本仓库不内置任何性能数值，所有指标均由当前环境中的训练、评估和基准测试脚本实际产生。

## 主要特性

- **两套数据管线**：SeaDroneSee（COCO 标注，5 类）与 Airbus Ship（官方 RLE 标注，1 类）。
- **软前景先验**：由背景过滤文本输出生成，可选重标定（`masks_recal`），支持配对检查与
  训练前的覆盖率审计。
- **受控对比实验**：`fixed`、`original`、`owrt`、`capacity` 四种方法共用同一引擎、
  数据清单和评估协议。
- **复杂度与效率测试**：参数量、融合后权重体积、dense-equivalent GFLOPs、验证延迟/FPS
  以及峰值显存。
- **可移植配置**：所有数据路径均可通过环境变量配置，不依赖本机绝对路径。
- **适配 PyCharm**：所有顶层入口脚本均可直接运行，无需命令行参数。

## 仓库结构

```text
Code/
├── README.md                         英文文档
├── README.zh-CN.md                   中文文档
├── LICENSE                           AGPL-3.0 许可证
├── requirements.txt                  Python 依赖
├── result.xlsx                       实验对比结果（TinyWOD 与 SeaDroneSee）
├── run_focus_A.py                    SeaDroneSee 端到端训练入口
├── run_experiment.py                 训练 / 评估 / 基准测试 / 对比实验引擎
├── train_owrt.py                     OWRT-DETR 基线训练入口
├── benchmark_owrt.py                 延迟与内存基准测试入口
├── test_sds.py                       验证集评估与测试集推理
├── prepare_sds_data.py               SeaDroneSee COCO -> YOLO 数据集构建
├── prepare_conf_prior.py             背景过滤 txt -> 软先验掩码
├── prepare_owrt_data.py              Airbus / OWRT 数据集构建
├── audit_focus_prior.py              数据完整性与先验覆盖率审计
├── incremental_train_new_dataset.py  在 VOC 格式新数据集上的增量微调
├── sds_data_exp.yaml                 SeaDroneSee 配置（原始先验）
├── sds_data_exp_recal.yaml           SeaDroneSee 配置（重标定先验）
├── owrt_data.yaml                    OWRT / Airbus 数据配置
├── ultralytics/                      修改后的 Ultralytics 源码
│   └── cfg/models/OWRT/
│       ├── Focus_A.yaml              FAQC-DETR 模型配置
│       ├── Focus_A_original.yaml     早期 FAQC-DETR 配置
│       ├── Focus_A_capacity.yaml     投影方式消融配置
│       ├── Focus_A_baseline.yaml     不使用先验掩码的基线配置
│       ├── Focus_B.yaml              FAQC-DETR 备选配置
│       ├── OWRT.yaml                 OWRT 基线网络
│       └── OWRT_reference.yaml       OWRT 参考配置
└── video.mp4                         演示视频（可选）
```

运行时生成、不纳入版本控制的目录：

- `datasets/` — 构建后的图像、标签与先验掩码。
- `runs/` — 训练日志、权重、验证指标与计时报告。
- `data/` — 外部输入数据集的默认存放位置。

## 环境要求

- Python 3.10–3.12（推荐 Python 3.11）
- PyTorch >= 2.0.1，torchvision >= 0.15.2
- 训练推荐使用支持 CUDA 的 NVIDIA GPU；CPU 可用于推理和小规模冒烟测试
- SeaDroneSee 数据集视图与先验掩码约需 20 GB 可用磁盘空间（尽可能使用硬链接）

完整依赖见 `requirements.txt`。

## 安装步骤

### 1. 创建虚拟环境

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

### 2. 安装 PyTorch

请先根据本机 CUDA 驱动或 CPU 环境安装对应的 PyTorch 版本，例如：

```bash
# CUDA 12.4
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 仅 CPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### 3. 安装其余依赖

```bash
pip install -r requirements.txt
```

### 4. 验证安装

```bash
python -c "import torch, torchvision, cv2, yaml, timm; print(torch.__version__, torch.cuda.is_available())"
python -c "from ultralytics import RTDETR; print('ultralytics import OK')"
```

## 数据准备

所有外部数据路径均通过环境变量配置。下文给出默认位置，可按本机实际情况修改。

### SeaDroneSee（5 类）

输入目录结构：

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

默认路径：

- `SDS_IMAGE_ROOT` = `<项目根目录>/data/SeaDroneSee`
- `SDS_BG_OUT` = `<项目根目录>/data/sds_bg_output`

环境变量设置示例：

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

背景过滤文本包含头部信息（`# grid_w=...`、`# grid_h=...`）以及若干行
`x y d0 d1 margin raw`。软先验掩码可由 `run_focus_A.py` 自动生成，也可手动执行：

```bash
python prepare_sds_data.py
python prepare_conf_prior.py
```

输出内容：

- `datasets/sds/` — 图像、YOLO 标签与 `manifest.json`
- `datasets/conf_prior_sds/masks/` — 原始软掩码
- `datasets/conf_prior_sds/masks_recal/` — 重标定后的软掩码
- `sds_data_exp_recal.yaml` — 使用相对路径生成的数据配置

### Airbus Ship / OWRT 基线（1 类）

```text
<OWRT_ORIGINAL_IMAGES>/{train,val,test}/*.jpg
<OWRT_RESULTS2_ROOT>/AS（real）_{train,val,test}/*.jpg
<OWRT_GT_CSV>  （Airbus train_ship_segmentations_v2.csv）
```

环境变量：`OWRT_ORIGINAL_IMAGES`、`OWRT_RESULTS2_ROOT`、`OWRT_GT_CSV`、
`OWRT_DATASET_OUT`（默认 `datasets/owrt`）、`OWRT_MASK_COLOR_TOLERANCE`（默认 `8`）。

```bash
python prepare_owrt_data.py
```

## 快速开始

### 在 PyCharm 中运行

1. 用 PyCharm 打开本 `Code` 文件夹作为项目。
2. 选择在[安装步骤](#安装步骤)中创建的 Python 解释器。
3. 设置数据集环境变量（或修改 `run_focus_A.py` 顶部的常量）。
4. 打开 `run_focus_A.py`，点击 **Run** 运行。

脚本会自动准备 `datasets/sds`、生成并重标定先验掩码、写出 `sds_data_exp_recal.yaml`，
然后开始训练。每次训练都会在 `runs/` 下创建新的带时间戳的独立目录。

### 在终端中运行

```bash
python run_focus_A.py
```

常用环境变量：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `SDS_IMAGE_ROOT` | `data/SeaDroneSee` | SeaDroneSee 图像与标注根目录 |
| `SDS_BG_OUT` | `data/sds_bg_output` | 背景过滤文本输出根目录 |
| `FOCUS_EPOCHS` | `150` | 单次训练轮数 |
| `FOCUS_REPEATS` | `2` | 顺序运行次数 |
| `FOCUS_DELAY_HOURS` | `0` | 可选延时启动小时数 |
| `FOCUS_RECAL_MODE` | `floor_pct` | 先验重标定模式 |
| `FOCUS_RECAL_PCT` | `99.0` | 重标定使用的分位数 |

## 训练与评估

### 审计数据集与先验

```bash
python audit_focus_prior.py --focus-yaml sds_data_exp_recal.yaml --strict
```

输出图像/标签/掩码完整性、常量掩码数量、先验对所有 GT 框及小目标框的覆盖率，以及可选的
与基线 YAML 的公平性检查。

### 训练 FAQC-DETR

```bash
python run_experiment.py --action train --method fixed \
  --data sds_data_exp_recal.yaml --output runs/fixed_seed0 \
  --epochs 150 --batch 8 --workers 4 --device 0
```

`--output` 指定的目录不能已存在。没有 GPU 时使用 `--device cpu`。

### 评估指定权重

```bash
python run_experiment.py --action evaluate --method fixed \
  --data sds_data_exp_recal.yaml \
  --checkpoint runs/fixed_seed0/weights/last.pt \
  --split val --device 0 --output runs/fixed_seed0_val
```

`--split` 可选 `val` 或 `test`。

### SeaDroneSee 验证与测试集推理

```bash
python test_sds.py
```

该脚本会使用 `runs/` 下最新的 `best.pt` 在验证集上计算指标，并将测试集预测结果写入
`runs/sds_test/predict/labels/*.txt`。

### 多方法对比

```bash
python run_experiment.py --action compare \
  --data sds_data_exp_recal.yaml \
  --output runs/compare_v1 \
  --device 0 --epochs 150 --seeds 0 1 2 3 4 --resize stretch
```

可用方法：`fixed`、`original`、`owrt`、`capacity`。可加 `--amp` 使用混合精度训练，或加
`--resize letterbox` 使用保持宽高比的缩放方式。所有训练结束后才统一进行测试评估与基准测试。

### 延迟与内存基准测试

```bash
python benchmark_owrt.py --method fixed \
  --data sds_data_exp_recal.yaml \
  --checkpoint runs/fixed_seed0/weights/last.pt \
  --output runs/fixed_timing --device 0 --warmup 5 --runs 20
```

### 训练 OWRT-DETR 基线

```bash
python train_owrt.py --data owrt_data.yaml --output runs/owrt_seed0 --epochs 150 --device 0
```

### 在 VOC 格式新数据集上增量微调

设置 `BASE_WEIGHTS`（或 `BASE_RUN_DIR`）、`INCREMENTAL_DATA_ROOT`，可选设置
`INCREMENTAL_OUTPUT_ROOT`，然后运行：

```bash
python incremental_train_new_dataset.py
```

## 配置说明

### 数据 YAML

| 字段 | 说明 |
|---|---|
| `path` | 数据集根目录，相对 YAML 文件或绝对路径 |
| `train`、`val`、`test` | 各划分目录，相对 `path` |
| `nc`、`names` | 类别数量与类别名称 |
| `mask_dir` | 配对先验掩码目录，相对 `path` 或绝对路径 |
| `mask_suffix` | 掩码文件后缀（默认 `.png`） |
| `mask_required` | 缺少配对掩码时报错 |
| `mask_from_image` | 从图像自身推导掩码（不依赖外部先验） |
| `mask_fill_bgr`、`mask_color_tolerance` | 红底过滤图转掩码时使用的填充色与容差 |

### 模型 YAML

`ultralytics/cfg/models/OWRT/Focus_A.yaml` 主要配置项：

| 字段 | 说明 |
|---|---|
| `mask_enabled` | 是否使用配对前景先验 |
| `mask_topk` | 注意力中考虑的先验 token 数量 |
| `prior_fusion_mode` | query 引导方式：`competitive`、`residual` 或 `legacy` |
| `prior_query_gain` | query 选择中先验偏置的强度 |
| `prior_value_mode` | value 加权方式：`none`、`contrast` 或 `residual` |
| `fgn_enabled` | 前景引导 neck 门控 |
| `decoder_value_projection` | decoder value 投影：`independent` 或 `shared` |
| `box_precision_fp32` | 是否使用 FP32 计算框回归几何量 |

## AI 辅助配置与运行

可将下方提示词直接复制给能够访问本仓库的 AI 编程助手（Claude Code、Cursor、GitHub
Copilot Chat、PyCharm AI Assistant 等），让助手自动完成环境配置、数据定位和运行验证。

```text
请协助我在当前文件夹中配置并运行这个 FAQC-DETR 仓库。请严格按下面步骤执行，
并如实报告每条命令、输出结果和错误信息。

1. 先检查仓库：
   - 阅读 README.zh-CN.md、requirements.txt、run_focus_A.py、run_experiment.py 以及
     ultralytics/cfg/models/OWRT/Focus_A.yaml。
   - 除我明确要求外，不要修改模型代码、YAML 模型定义或已有实验结果。

2. 检查系统环境：
   - 报告操作系统、Python 版本（优先 3.10-3.12）、可用磁盘空间，以及 nvidia-smi 和
     CUDA 是否可用。
   - 如果缺少 Python 或版本过低，告诉我安装方法；不要擅自下载大型文件。

3. 配置 Python 环境：
   - 在仓库根目录创建名为 .venv 的虚拟环境并激活。
   - 先安装 PyTorch：
       * 如果有可用 CUDA，请从 https://download.pytorch.org/whl/ 选择匹配的 cuXX 版本
         安装 torch 和 torchvision；
       * 否则安装 CPU 版本。
   - 执行：pip install -r requirements.txt
   - 验证：
       python -c "import torch, torchvision, cv2, yaml, timm; print(torch.__version__, torch.cuda.is_available())"
       python -c "from ultralytics import RTDETR; print('ultralytics import OK')"

4. 定位数据集：
   - SeaDroneSee 需要 SDS_IMAGE_ROOT（包含 annotations/instances_train.json、
     annotations/instances_val.json 和 images/{train,val,test}）以及 SDS_BG_OUT
     （包含 AS（data）_{train,val,test}/*.txt）。
   - 默认位置为 ./data/SeaDroneSee 和 ./data/sds_bg_output。
   - 检查环境变量或默认目录是否存在；如果数据缺失，请询问我正确的数据路径，不要生成
     伪造数据。
   - 在当前终端会话中设置 SDS_IMAGE_ROOT 和 SDS_BG_OUT。

5. 准备并检查数据：
   - 先执行数据准备（构造 datasets/sds、生成掩码、重标定并写出
     sds_data_exp_recal.yaml）：
       python -c "import run_focus_A; run_focus_A.prepare_data()"
   - 执行审计：
       python audit_focus_prior.py --focus-yaml sds_data_exp_recal.yaml --strict
     报告任何缺失图像、标签或掩码。

6. 冒烟测试（仅在数据可用时）：
   - 使用全新的输出目录执行 1 轮小批量训练：
       python run_experiment.py --action train --method fixed --data sds_data_exp_recal.yaml --output runs/smoke_fixed --epochs 1 --batch 2 --workers 0 --device 0
     没有 GPU 时把 --device 改为 cpu。若失败，请分析报错并给出修复方案，不要删除日志。

7. 完整运行：
   - 冒烟测试通过后，执行完整训练：
       python run_focus_A.py
     （或按 README.zh-CN.md 中 run_experiment.py 的命令并指定我需要的轮数。）
   - 训练完成后，按 README.zh-CN.md 执行验证/评估与基准测试。

8. 最终报告：
   - 汇总环境信息、数据路径、实际执行的命令、输出目录、验证指标（mAP50-95、mAP50、
     APsmall）、计时结果以及未解决的问题。没有看到命令输出时不要编造指标或声称成功。
```

英文版提示词见 [README.md](README.md)。

## 引用

本仓库基于 **OWRT-DETR** 修改。使用本代码或 OWRT-DETR 基线时，请引用原论文：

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

- 论文 DOI：[10.1109/TGRS.2025.3560928](https://doi.org/10.1109/TGRS.2025.3560928)
- 原仓库：<https://github.com/mshauima/OWRT-DETR>

若基于本修改版继续开展工作，请同时注明本衍生工作并引用上述 OWRT-DETR 论文。

## 许可证

本项目采用 **GNU Affero General Public License v3.0（AGPL-3.0）**，该许可证继承自
OWRT-DETR 所使用的 Ultralytics 源码。完整条款见 [`LICENSE`](LICENSE)。

## 致谢

- [OWRT-DETR](https://github.com/mshauima/OWRT-DETR)：原始网络结构与训练配方。
- [Ultralytics](https://github.com/ultralytics/ultralytics)：RT-DETR 实现与训练框架。
- SeaDroneSee 与 Airbus Ship 数据集社区。
