# FAQC-DETR: Foreground Prior-Guided Asymmetric Query Competition

[English](README.md) | **简体中文**

面向无人机航拍图像小目标检测的研究代码，基于
[OWRT-DETR](https://github.com/mshauima/OWRT-DETR) 与 Ultralytics 的 RT-DETR 实现修改而来。

检测器的输入为原始 RGB 图像以及可选的软前景先验掩码（由上游背景过滤模块生成）。先验用于
引导 query 选择与跨尺度特征融合，同时保留完整的 dense memory 与标准 RT-DETR 训练目标。

实验使用的数据集为 **SeaDroneSee** 与 **TinyWOD**，两个数据集上的对比结果保存在
[`result.xlsx`](result.xlsx)。

> **来源说明。** 本仓库是在 [OWRT-DETR](https://github.com/mshauima/OWRT-DETR) 基础上修改的
> 版本。原始 OWRT-DETR 的网络结构、训练配方和仓库组织是本研究工作的基础。使用本代码时请
> 引用 OWRT-DETR 原论文（见[引用](#引用)）。

---

## 目录

- [项目简介](#项目简介)
- [数据集](#数据集)
- [仓库文件](#仓库文件)
- [环境要求](#环境要求)
- [安装步骤](#安装步骤)
- [SeaDroneSee 数据准备](#seadronesee-数据准备)
- [快速开始](#快速开始)
- [训练与评估](#训练与评估)
- [配置说明](#配置说明)
- [AI 辅助配置与运行](#ai-辅助配置与运行)
- [引用](#引用)
- [许可证](#许可证)
- [致谢](#致谢)

---

## 项目简介

- 检测输入为原始 RGB 图像；前景先验是通过 `mask_dir` 独立提供的软掩码。
- 轻量 neck 结合 `FocusLateral`、`FocusFusion`、`RepC3` 与小目标分支
  （`SPDConv`、`Threedstack`、`Soem`）。
- 解码器使用 300 个 query、6 层，并采用逐层独立的 value 投影
  （`decoder_value_projection: independent`）。
- Query 选择采用竞争式先验模式（`prior_fusion_mode: competitive`）。
- 所有对比方法共用同一训练协议：AdamW、恒定学习率、stretch 或 letterbox 缩放、不使用
  预训练权重、关闭 mosaic 与 mixup。
- 验证阶段报告 precision、recall、mAP50、mAP50-95 以及 COCO 风格的小目标指标
  `mAP50-95-small`（原图中面积小于 32×32 像素的目标框）。

## 数据集

### SeaDroneSee

- 5 个类别：`swimmer`、`boat`、`jetski`、`life_saving_appliances`、`buoy`。
- COCO 标注：`instances_train.json` 与 `instances_val.json`。
- 软前景先验由上游背景过滤模块的文本输出生成。

### TinyWOD

- 对比实验使用的第二个数据集，结果见 `result.xlsx`。

`result.xlsx` 记录了两个数据集上的 precision、recall、mAP50、mAP50-95 与
mAP50-95-small。

## 仓库文件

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

`datasets/`、`runs/` 为运行时生成的目录；外部输入数据集默认从 `data/` 读取，可通过环境变量
修改。

## 环境要求

- Python 3.10–3.12（推荐 Python 3.11）
- PyTorch >= 2.0.1，torchvision >= 0.15.2
- 训练推荐使用支持 CUDA 的 NVIDIA GPU；CPU 可用于推理和小规模冒烟测试
- SeaDroneSee 数据集视图与先验掩码需要足够的磁盘空间（图像尽可能使用硬链接）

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

## SeaDroneSee 数据准备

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

`SDS_BG_OUT` 是 SeaDroneSee 上游背景过滤模块的输出根目录，每个 txt 文件保存一张图像的
前景候选。默认路径：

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

每个 txt 文件以 `# image_w=`、`# image_h=`、`# grid_w=`、`# grid_h=` 头部行开头，其后
每行格式为 `x y d0 d1 margin raw`。

软先验掩码可由 `run_focus.py` 自动生成，也可手动执行：

```bash
python prepare_sds_data.py
python prepare_conf_prior.py
```

输出内容：

- `datasets/sds/` — 图像、YOLO 标签与 `manifest.json`
- `datasets/conf_prior_sds/masks/` — 原始软掩码
- `datasets/conf_prior_sds/masks_recal/` — 重标定后的软掩码，由 `run_focus.py` 写出
- `sds_data_exp_recal.yaml` — 数据配置，由 `run_focus.py` 写出

## 快速开始

### 在 PyCharm 中运行

1. 用 PyCharm 打开本仓库根目录作为项目。
2. 选择在[安装步骤](#安装步骤)中创建的 Python 解释器。
3. 设置数据集环境变量，或修改 `run_focus.py` 顶部的常量。
4. 打开 `run_focus.py`，点击 **Run** 运行。

`run_focus.py` 会构建 `datasets/sds`、生成并重标定先验掩码、校验图像与掩码的配对关系、
写出 `sds_data_exp_recal.yaml`，然后以 `fixed` 方法训练 `FOCUS_REPEATS` 次，每次
`FOCUS_EPOCHS` 轮。每次训练都会在 `runs/` 下创建新的带时间戳的独立目录。

### 在终端中运行

```bash
python run_focus.py
```

其余参数会原样传给 `run_experiment.py`，例如：

```bash
python run_focus.py --device 0 --batch 8 --workers 4
```

环境变量：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `SDS_IMAGE_ROOT` | `data/SeaDroneSee` | SeaDroneSee 图像与标注根目录 |
| `SDS_BG_OUT` | `data/sds_bg_output` | 背景过滤文本输出根目录 |
| `FOCUS_EPOCHS` | `150` | 单次训练轮数 |
| `FOCUS_REPEATS` | `2` | 顺序运行次数 |
| `FOCUS_DELAY_HOURS` | `0` | 延时启动小时数 |
| `FOCUS_RECAL_MODE` | `floor_pct` | 先验重标定模式（`floor_pct`、`floor`、`none`） |
| `FOCUS_RECAL_PCT` | `99.0` | 重标定使用的分位数 |

## 训练与评估

### 审计数据集与先验

```bash
python audit_focus_prior.py --focus-yaml sds_data_exp_recal.yaml --strict
```

检查图像、标签与掩码的完整性，常量掩码数量，以及先验对所有 GT 框和小目标框的覆盖率；
报告写入 `runs/prior_audit.json`。添加 `--owt-yaml <data.yaml>` 可与基线数据配置对比
图像与标签。

### 训练 FAQC-DETR

```bash
python run_experiment.py --action train --method fixed \
  --data sds_data_exp_recal.yaml --output runs/fixed_seed0 \
  --epochs 150 --batch 8 --workers 4 --device 0
```

`--output` 指定的目录不能已存在。没有 GPU 时使用 `--device cpu`。可用方法：`fixed`、
`original`、`capacity`、`owrt`。可加 `--resize letterbox` 使用 letterbox 缩放，或加
`--amp` 使用混合精度。

### 评估指定权重

```bash
python run_experiment.py --action evaluate --method fixed \
  --data sds_data_exp_recal.yaml \
  --checkpoint runs/fixed_seed0/weights/last.pt \
  --split val --device 0 --output runs/fixed_seed0_val
```

`--split` 可选 `val` 或 `test`（默认 `test`）。指标写入输出目录下的 `metrics.json`。

### SeaDroneSee 验证与测试集推理

```bash
python test_sds.py
```

使用 `runs/` 下最新的 `best.pt` 在验证集上计算指标，并将测试集预测结果写入
`runs/sds_test/predict/labels/*.txt`。

### 多方法对比

```bash
python run_experiment.py --action compare \
  --data sds_data_exp_recal.yaml \
  --output runs/compare_v1 \
  --device 0 --epochs 150 --seeds 0 1 2 3 4 --resize stretch
```

默认方法列表为 `owrt original fixed capacity`；汇总需要包含 `owrt`、`original`、`fixed`。
所有训练结束后才统一进行测试评估与基准测试；汇总写入 `summary.json` 和
`full_validation_curves.png`。

### 延迟与内存基准测试

```bash
python benchmark_owrt.py --method fixed \
  --data sds_data_exp_recal.yaml \
  --checkpoint runs/fixed_seed0/weights/last.pt \
  --output runs/fixed_timing --device 0 --warmup 5 --runs 20
```

写出 `timing.json`，包含参数量、融合后权重体积、延迟采样与统计结果以及峰值内存。

### 训练 OWRT-DETR 基线

```bash
python train_owrt.py --data sds_data_exp_recal.yaml \
  --output runs/owrt_seed0 --epochs 150 --device 0
```

### 在 VOC 格式数据集上增量微调

设置 `BASE_WEIGHTS`（或 `BASE_RUN_DIR`）、`INCREMENTAL_DATA_ROOT`，可选设置
`INCREMENTAL_OUTPUT_ROOT`，然后运行：

```bash
python incremental_train_new_dataset.py
```

## 配置说明

### 方法

| `--method` | 模型 YAML |
|---|---|
| `fixed` | `ultralytics/cfg/models/OWRT/Focus_A.yaml` |
| `original` | `ultralytics/cfg/models/OWRT/Focus_A_original.yaml` |
| `capacity` | `ultralytics/cfg/models/OWRT/Focus_A_capacity.yaml` |
| `owrt` | `ultralytics/cfg/models/OWRT/OWRT_reference.yaml` |

`ultralytics/cfg/models/OWRT/` 下还包含 `Focus_A_baseline.yaml`、`Focus_B.yaml` 与
`OWRT.yaml`。

### 数据 YAML

| 字段 | 说明 |
|---|---|
| `path` | 数据集根目录，相对 YAML 文件或绝对路径 |
| `train`、`val`、`test` | 各划分目录，相对 `path` |
| `nc`、`names` | 类别数量与类别名称 |
| `mask_dir` | 配对先验掩码目录，相对 `path` 或绝对路径 |
| `mask_suffix` | 掩码文件后缀（默认 `.png`） |
| `mask_required` | 缺少配对掩码时报错 |
| `mask_from_image` | 从图像自身推导掩码，不依赖外部先验 |
| `mask_fill_bgr`、`mask_color_tolerance` | 由填充图推导掩码时使用的填充色（BGR）与容差 |

### 模型 YAML

`ultralytics/cfg/models/OWRT/Focus_A.yaml` 主要配置项：

| 字段 | 取值 | 说明 |
|---|---|---|
| `mask_enabled` | `true` | 是否使用配对前景先验 |
| `mask_topk` | `128` | 与先验 token 一起保留的非前景上下文 token 数量 |
| `prior_fusion_mode` | `competitive` | query 引导方式：`competitive`、`residual` 或 `legacy` |
| `prior_query_gain` | `0.25` | query 选择中先验偏置的强度 |
| `prior_value_mode` | `none` | value 加权方式：`none`、`contrast` 或 `residual` |
| `prior_value_gain`、`prior_value_min`、`prior_value_max` | `0.35`、`0.75`、`1.25` | value 加权范围 |
| `bg_value_weight` | `0.25` | 背景上下文 token 的 value 权重 |
| `prior_dropout` | `0.1` | 训练时按样本丢弃先验的概率 |
| `fg_loss_lambda` | `0.0` | 前景先验引导分类的 query 加权强度（0 表示不启用） |
| `fgn_enabled` | `false` | 前景引导 neck 门控 |
| `decoder_value_projection` | `independent` | decoder value 投影方式：`independent` 或 `shared` |
| `box_precision_fp32` | `true` | 是否使用 FP32 计算框回归几何量 |

## AI 辅助配置与运行

可将下方提示词直接复制给能够访问本仓库的 AI 编程助手（Claude Code、Cursor、GitHub
Copilot Chat、PyCharm AI Assistant 等），让助手自动完成环境配置、数据定位和运行验证。

```text
请协助我在当前文件夹中配置并运行这个 FAQC-DETR 仓库。请严格按下面步骤执行，
并如实报告每条命令、输出结果和错误信息。

1. 先检查仓库：
   - 阅读 README.zh-CN.md、requirements.txt、run_focus.py、run_experiment.py 以及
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
       python -c "import run_focus; run_focus.prepare_data()"
   - 执行审计：
       python audit_focus_prior.py --focus-yaml sds_data_exp_recal.yaml --strict
     报告任何缺失图像、标签或掩码。

6. 冒烟测试（仅在数据可用时）：
   - 使用全新的输出目录执行 1 轮小批量训练：
       python run_experiment.py --action train --method fixed --data sds_data_exp_recal.yaml --output runs/smoke_fixed --epochs 1 --batch 2 --workers 0 --device 0
     没有 GPU 时把 --device 改为 cpu。若失败，请分析报错并给出修复方案，不要删除日志。

7. 完整运行：
   - 冒烟测试通过后，执行完整训练：
       python run_focus.py
     （或按 README.zh-CN.md 中 run_experiment.py 的命令并指定我需要的轮数。）
   - 训练完成后，按 README.zh-CN.md 执行验证/评估与基准测试。

8. 最终报告：
   - 汇总环境信息、数据路径、实际执行的命令、输出目录、验证指标（mAP50-95、mAP50、
     mAP50-95-small）、计时结果以及未解决的问题。没有看到命令输出时不要编造指标或声称成功。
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
- SeaDroneSee 与 TinyWOD 数据集社区。
