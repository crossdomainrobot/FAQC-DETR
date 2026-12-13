from __future__ import annotations

"""GT-supervised, foreground-safe background removal.

The legacy per-image HDBSCAN teacher remains in ``background_filter.py`` for
reproducible baseline experiments.  This module is the deployment-oriented
pipeline: expensive clustering is train-only and the exported checkpoint only
contains a tiny convolutional network plus compressed background prototypes.

SeaDroneSee 适配版（2026-10-03）：本副本位于 D:\\Seadronesee\\背景过滤，
只改动数据读取与输出准备层（COCO JSON GT、数据集自带的 train/val/test 划分、
4K 输出落盘格式），模型结构、训练算法、决策阈值与 ROI 校准逻辑与原版一致。
一键运行入口：直接 ``python 826_off.py``（所有默认路径已指向 SeaDroneSee），
输出统一写到 D:\\Seadronesee\\背景过滤\\输出。
"""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np

try:
    import cv2
except ImportError:  # Data-only unit tests can still import this module.
    cv2 = None

try:
    from scipy import ndimage as scipy_ndimage
except ImportError:  # OpenCV remains the primary deployment implementation.
    scipy_ndimage = None

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
except ImportError:  # Data-only unit tests can still import this module.
    torch = None
    nn = None
    F = None
    DataLoader = None
    Dataset = object


VALID_IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}
RANDOM_SEED = 42
FORMAT_VERSION = "gt_safe_background_v1"
SCRIPT_BUILD = "2026-08-28-fixed-080-adaptive-roi-e6-b112-quiet-v16"
TRAINING_ALGORITHM_VERSION = "fixed_080_adaptive_roi_e6_b112_v15"

# Deployment invariants.  These constants are intentionally not exposed as
# tunable CLI arguments and are never included in a validation sweep.
BACKGROUND_THRESHOLD = 0.719
MIN_FOREGROUND_RECALL = 0.975
MAX_ROI_AREA_SCALE = 1.10
DEFAULT_EPOCHS = 6
# 默认 image batch。RTX 5090 + Windows + CUDA 12.8（cu128）上驱动级 cudaMalloc
# 会在训练第二个 batch 时因碎片化失败（expandable_segments 在 Windows 不支持）：
# batch=64（峰值约 8.4GiB）会触发 OOM，batch=32（峰值约 4.6GiB）稳定通过。
# 旧机器 RTX 5070 Ti 用的是 CUDA 13.0（cu130）无此问题；本机驱动 576.88 最高只
# 支持 CUDA 12.9，故暂用 batch=32。数据加载是瓶颈且与 batch 无关，几乎不掉速。
# 可用 --batch-size 覆盖；升到 cu130（驱动≥580）后可再试 64/128。
FIXED_IMAGE_BATCH_SIZE = 32
TRAINING_METRICS_FIELDS = (
    "epoch",
    "train_loss",
    "val_loss",
    "foreground_preservation_recall",
    "background_removal_rate",
    "hard_foreground_recall",
)

# =============================================================================
# SeaDroneSee 适配（2026-10-03）
# -----------------------------------------------------------------------------
# 本副本只改动「数据读取 / 输出准备」层，模型结构、训练算法、决策阈值与
# ROI 校准逻辑与原版完全一致：
#   1. GT 从 Airbus CSV(RLE) 换成 SeaDroneSee COCO instances JSON
#      （bbox [x,y,w,h] 像素坐标，category 1..5 全部视为前景）。
#   2. 数据集已由 SeaDroneSee 官方划分好 train/val/test，不再做 7:2:1 切分，
#      三个 split 直接指向 Compressed Version/images/{split}。
#   3. 输出统一写到 D:\Seadronesee\背景过滤\输出（下游检测器直接读取）。
#   4. 4K 大图输出适配（不改算法，只改落盘格式）：
#      - data TXT 改在「最长边 TXT_GRID_MAX_SIDE 的降采样网格」上写棋盘格采样点，
#        避免 4K 全分辨率逐像素 TXT 体积失控（每图可上百 MB）；
#      - real 过滤图改存 JPG（质量 95），4K PNG 每张约 10MB+，JPG 约 1.5MB，
#        检测器输入不受影响。
# =============================================================================
DEFAULT_GT_JSON = Path(
    r"D:\Seadronesee\Compressed Version\annotations\instances_train.json"
)
DEFAULT_VAL_GT_JSON = Path(
    r"D:\Seadronesee\Compressed Version\annotations\instances_val.json"
)
# 原 Airbus 流程的 7:2:1 切分保留为历史常量（prepare_target_only_split 不再被
# 一键流程调用；SeaDroneSee 已自带划分）。
TARGET_ONLY_SOURCE_DIR = Path(
    r"D:\ASdata\train_v2"
)
TARGET_ONLY_SPLIT_ROOT = Path(
    r"D:\ASdata\target_only_split"
)
SPLIT_SEED = 0
SPLIT_TRAIN_RATIO = 0.7
SPLIT_VAL_RATIO = 0.2

DEFAULT_TRAIN_DIR = Path(r"D:\Seadronesee\Compressed Version\images\train")
DEFAULT_VAL_DIR = Path(r"D:\Seadronesee\Compressed Version\images\val")
DEFAULT_TEST_DIR = Path(r"D:\Seadronesee\Compressed Version\images\test")

RESULTS2_ROOT = Path(r"D:\Seadronesee\背景过滤\输出")
TXT_GRID_MAX_SIDE = 960  # data TXT 网格最长边（0=全分辨率，原行为）
REAL_OUTPUT_SUFFIX = ".jpg"  # real 过滤图输出格式（4K 下避免 PNG 体积失控）
DEFAULT_OUTPUT_DIR = RESULTS2_ROOT / "AS（label）_val"
DEFAULT_REAL_OUTPUT_DIR = RESULTS2_ROOT / "AS（real）_val"
DEFAULT_DATA_OUTPUT_DIR = RESULTS2_ROOT / "AS（data）_val"
DEFAULT_OUTPUT_CSV = RESULTS2_ROOT / "AS_val.csv"
DEFAULT_TEST_OUTPUT_DIR = RESULTS2_ROOT / "AS（label）_test"
DEFAULT_TEST_REAL_OUTPUT_DIR = RESULTS2_ROOT / "AS（real）_test"
DEFAULT_TEST_DATA_OUTPUT_DIR = RESULTS2_ROOT / "AS（data）_test"
DEFAULT_TEST_OUTPUT_CSV = RESULTS2_ROOT / "AS_test.csv"
DEFAULT_POST_OUTPUT_DIR = RESULTS2_ROOT / "AS（post）"
DEFAULT_POST_REAL_OUTPUT_DIR = RESULTS2_ROOT / "AS（real-post）"
DEFAULT_ROI_OUTPUT_DIR = RESULTS2_ROOT / "AS（roi）_val"
DEFAULT_TEST_ROI_OUTPUT_DIR = RESULTS2_ROOT / "AS（roi）_test"
DEFAULT_MODEL_PATH = RESULTS2_ROOT / "checkpoint等文件" / "safe_background.pt"

BLACK_BGR = np.array([0, 0, 0], dtype=np.uint8)
BLUE_BGR = np.array([255, 0, 0], dtype=np.uint8)
YELLOW_BGR = np.array([0, 255, 255], dtype=np.uint8)
REAL_BACKGROUND_BGR = np.array([0x43, 0x36, 0x7B], dtype=np.uint8)
OUTPUT_MARGIN_EPS = 1.0e-12
CC_STAT_LEFT = 0
CC_STAT_TOP = 1
CC_STAT_WIDTH = 2
CC_STAT_HEIGHT = 3
CC_STAT_AREA = 4


def require_cv2() -> None:
    if cv2 is None:
        raise RuntimeError("需要 OpenCV (opencv-python)，当前环境未安装。")


def require_torch() -> None:
    if torch is None:
        raise RuntimeError("训练/推理需要 PyTorch，当前环境未安装。")


def _connected_components_with_stats(
    mask: np.ndarray,
    connectivity: int,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """OpenCV-compatible CCA with a SciPy fallback for data-only tests."""
    binary = np.asarray(mask, dtype=np.uint8)
    if cv2 is not None:
        return cv2.connectedComponentsWithStats(
            binary,
            connectivity=int(connectivity),
            ltype=cv2.CV_32S,
        )
    if scipy_ndimage is None:
        raise RuntimeError("连通域处理需要 OpenCV 或 SciPy")
    structure = scipy_ndimage.generate_binary_structure(
        2, 1 if int(connectivity) == 4 else 2
    )
    labels, foreground_count = scipy_ndimage.label(binary > 0, structure=structure)
    count = int(foreground_count) + 1
    labels = labels.astype(np.int32, copy=False)
    stats = np.zeros((count, 5), dtype=np.int32)
    centroids = np.zeros((count, 2), dtype=np.float64)
    stats[0, CC_STAT_AREA] = int((labels == 0).sum())
    objects = scipy_ndimage.find_objects(labels, max_label=foreground_count)
    for label, slices in enumerate(objects, start=1):
        if slices is None:
            continue
        y_slice, x_slice = slices
        component = labels[y_slice, x_slice] == label
        area = int(component.sum())
        stats[label] = (
            int(x_slice.start),
            int(y_slice.start),
            int(x_slice.stop - x_slice.start),
            int(y_slice.stop - y_slice.start),
            area,
        )
        # ``component`` is the exact local slice for this label.  Scanning it
        # avoids rescanning the full-resolution label image once per component
        # while producing the same global coordinates and centroid values.
        y_coords, x_coords = np.nonzero(component)
        x_coords = x_coords + int(x_slice.start)
        y_coords = y_coords + int(y_slice.start)
        centroids[label] = (float(x_coords.mean()), float(y_coords.mean()))
    return count, labels, stats, centroids


def _format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _json_default(value):
    """Fallback serializer for console/report JSON; never dump raw binary blobs."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"binary_bytes": len(value)}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return {"ndarray_shape": list(value.shape), "dtype": str(value.dtype)}
    if torch is not None and isinstance(value, torch.Tensor):
        return {
            "tensor_shape": list(value.shape),
            "dtype": str(value.dtype),
            "device": str(value.device),
        }
    raise TypeError(f"Object of type {value.__class__.__name__} is not JSON serializable")


def write_json_report(path: Path, payload: dict) -> Path:
    """Persist detailed diagnostics without flooding the progress console."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )
    return path


def _metric_percent(metrics: dict, key: str) -> str:
    value = metrics.get(key)
    return "n/a" if value is None else f"{100.0 * float(value):.3f}%"


def print_evaluation_summary(label: str, metrics: dict) -> None:
    """One-line evaluation summary; full metrics belong in JSON reports."""
    print(
        f"[{label}] images={int(metrics.get('images', 0)):,} | "
        f"loss={float(metrics.get('loss', float('nan'))):.6f} | "
        f"FG保留={_metric_percent(metrics, 'foreground_preservation_recall')} | "
        f"BG去除={_metric_percent(metrics, 'background_removal_rate')} | "
        f"困难FG={_metric_percent(metrics, 'hard_foreground_recall')}",
        flush=True,
    )


def _leakage_guard_json_summary(guard: dict | None) -> dict | None:
    """Remove Bloom-filter bytes while keeping all useful leakage-guard metadata."""
    if guard is None:
        return None
    image_ids = guard.get("image_ids")
    content_sha256 = guard.get("content_sha256")
    return {
        "image_ids": (
            None if image_ids is None else
            {key: value for key, value in image_ids.items() if key != "bits"}
        ),
        "content_sha256": (
            None if content_sha256 is None else
            {key: value for key, value in content_sha256.items() if key != "bits"}
        ),
        "storage_bytes_in_checkpoint": sum(
            len(item.get("bits", b""))
            for item in guard.values()
            if isinstance(item, dict)
        ),
    }


def _epoch_checkpoint_path(model_out: Path, epoch: int) -> Path:
    """Independent full-resume snapshot for one completed v10 epoch."""
    checkpoint_dir = model_out.parent / "checkpoints"
    return checkpoint_dir / (
        f"{model_out.stem}.{TRAINING_ALGORITHM_VERSION}."
        f"epoch_{int(epoch):03d}.resume.pt"
    )


def _gpu_memory_text(device) -> str:
    if torch is None or getattr(device, "type", "cpu") != "cuda":
        return "VRAM=CPU"
    allocated = torch.cuda.memory_allocated(device) / 1024 ** 3
    reserved = torch.cuda.memory_reserved(device) / 1024 ** 3
    peak = torch.cuda.max_memory_allocated(device) / 1024 ** 3
    return (
        f"VRAM={allocated:.2f}GiB allocated/"
        f"{reserved:.2f}GiB reserved, peak={peak:.2f}GiB"
    )


def print_live_progress(
    label: str,
    current: int,
    total: int,
    started: float,
    last_printed: float,
    *,
    interval_sec: float,
    extra: str = "",
) -> float:
    """Time-throttled progress output; always prints first and final item."""
    now = time.perf_counter()
    if current != 1 and current < total and now - last_printed < interval_sec:
        return last_printed
    elapsed = max(now - started, 1e-9)
    rate = current / elapsed
    remaining = max(0, total - current)
    eta = remaining / max(rate, 1e-9)
    percent = 100.0 * current / max(1, total)
    suffix = f" | {extra}" if extra else ""
    print(
        f"[{label}] {current}/{total} ({percent:6.2f}%)"
        f" | 已用={_format_duration(elapsed)}"
        f" | ETA={_format_duration(eta)}"
        f" | {rate:.2f}项/s{suffix}",
        flush=True,
    )
    return now


def seed_everything(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def imread_unicode(path: Path) -> np.ndarray:
    require_cv2()
    encoded = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图片: {path}")
    return image


def imwrite_unicode(path: Path, image: np.ndarray) -> None:
    """写图片, 原子落盘(临时文件+替换): 进程中途被杀也不会留下半截文件。

    先用原始后缀编码到内存(OpenCV 无法从 .tmp 后缀推断格式), 再写入
    ``<name>.tmp`` 后原子替换, 与续跑时的「存在即视为完成」语义严格一致。
    """
    require_cv2()
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix or ".png"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise ValueError(f"无法编码图片: {path}")
    tmp = path.with_name(path.name + ".tmp")
    encoded.tofile(str(tmp))
    os.replace(tmp, path)


@dataclass
class DataConfig:
    image_column: str = "ImageId"
    rle_column: str = "EncodedPixels"
    rle_order: str = "F"
    rle_one_indexed: bool = True
    strict_csv_coverage: bool = True
    verify_content_leakage: bool = True
    margin_image_ratio: float = 0.0025
    margin_patch_ratio: float = 0.004
    margin_min_pixels: int = 2
    margin_max_pixels: int = 16

    def validate(self) -> None:
        if self.rle_order not in {"F", "C"}:
            raise ValueError("rle_order 必须为 F（列优先）或 C（行优先）")
        if self.margin_image_ratio < 0 or self.margin_patch_ratio < 0:
            raise ValueError("safety margin ratio 不能为负数")
        if self.margin_min_pixels < 0:
            raise ValueError("margin_min_pixels 不能为负数")
        if self.margin_max_pixels < self.margin_min_pixels:
            raise ValueError("margin_max_pixels 不能小于 margin_min_pixels")


@dataclass
class ModelConfig:
    width: int = 16
    embedding_dim: int = 16
    feature_stride: int = 4
    k_train: int = 128
    k_infer_max: int = 96
    memory_max: int = 24
    prototype_update_every: int = 2
    prototype_ema_momentum: float = 0.90
    prototype_samples: int = 200_000
    prototype_samples_per_batch: int = 8192
    kmeans_iterations: int = 20
    merge_similarity: float = 0.97
    min_cluster_fraction: float = 0.0005
    proto_temperature: float = 0.08
    hard_foreground_quantile: float = 0.75
    hard_foreground_margin: float = 0.45
    background_compact_margin: float = 0.65

    def validate(self) -> None:
        if self.width < 8 or self.embedding_dim < 4:
            raise ValueError("width 至少为8，embedding_dim 至少为4")
        if self.feature_stride != 4:
            raise ValueError("当前轻量网络固定 feature_stride=4")
        if not 1 <= self.k_infer_max <= self.k_train:
            raise ValueError("必须满足 1 <= k_infer_max <= k_train")
        if self.memory_max < 0:
            raise ValueError("memory_max 不能为负数")
        if not 0.0 <= self.prototype_ema_momentum < 1.0:
            raise ValueError("prototype_ema_momentum 必须位于 [0,1)")


@dataclass
class DecisionConfig:
    # v15 deliberately uses one fixed core operating threshold.  The remaining
    # thresholds have different semantics (foreground veto / retrieval gate)
    # and are fixed rather than searched during validation.
    background_threshold: float = BACKGROUND_THRESHOLD
    foreground_veto_threshold: float = 0.36
    uncertainty_margin: float = 0.04
    complexity_threshold: float = 0.30
    memory_similarity_threshold: float = 0.68
    memory_weight: float = 0.14
    query_grid: int = 12
    max_query_count: int = 256
    min_foreground_recall: float = MIN_FOREGROUND_RECALL
    hard_foreground_quantile: float = 0.75

    def __setattr__(self, name: str, value) -> None:
        if name == "background_threshold" and not math.isclose(
            float(value), BACKGROUND_THRESHOLD, rel_tol=0.0, abs_tol=1.0e-12
        ):
            raise ValueError(
                f"background_threshold 不可修改，固定为 {BACKGROUND_THRESHOLD:.2f}"
            )
        super().__setattr__(name, value)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not math.isclose(
            float(self.background_threshold), BACKGROUND_THRESHOLD,
            rel_tol=0.0, abs_tol=1.0e-12,
        ):
            raise ValueError(
                f"background_threshold 已固定为 {BACKGROUND_THRESHOLD:.2f}，"
                f"实际={self.background_threshold}"
            )
        if not math.isclose(
            float(self.min_foreground_recall), MIN_FOREGROUND_RECALL,
            rel_tol=0.0, abs_tol=1.0e-12,
        ):
            raise ValueError(
                f"min_foreground_recall 已固定为 {MIN_FOREGROUND_RECALL:.3f}，"
                f"实际={self.min_foreground_recall}"
            )
        probabilities = (
            self.background_threshold,
            self.foreground_veto_threshold,
            self.complexity_threshold,
            self.memory_similarity_threshold,
        )
        if any(not 0.0 <= value <= 1.0 for value in probabilities):
            raise ValueError("决策概率/相似度阈值必须位于 [0,1]")
        if self.uncertainty_margin < 0:
            raise ValueError("uncertainty_margin 不能为负数")
        if self.query_grid < 1 or self.max_query_count < 1:
            raise ValueError("retrieval query 配置必须为正数")
        if not 0.0 < self.min_foreground_recall <= 1.0:
            raise ValueError("min_foreground_recall 必须位于 (0,1]")


@dataclass
class TrainConfig:
    epochs: int = DEFAULT_EPOCHS
    warmup_epochs: int = 1
    batch_size: int = FIXED_IMAGE_BATCH_SIZE
    patch_size: int = 384
    patches_per_image: int = 2
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-4
    num_workers: int = -1
    prefetch_factor: int = 3
    amp: bool = True
    channels_last: bool = True
    resume: bool = True
    max_train_batches: int = 0
    max_val_images: int = 0
    progress_interval_sec: float = 5.0
    foreground_loss_weight: float = 1.0
    background_loss_weight: float = 0.7
    prototype_loss_weight: float = 0.25
    hard_foreground_weight: float = 2.0
    early_stopping_patience: int = 18
    gradient_diagnostics: bool = False
    gradient_diagnostic_every: int = 1
    diagnostic_val_images: int = 0


@dataclass
class PostProcessConfig:
    """Lightweight deployment-only region regularization.

    Automatic values are calibrated on validation GT before the frozen test is
    touched.  Expansion is component-confidence driven and area-capped; fixed
    pixel padding is deliberately not part of the deployment configuration.
    """

    connectivity: int = 8
    min_candidate_area: int = 0
    confidence_statistic: str = "auto"
    confidence_expansion_threshold: float = -1.0
    confidence_expansion_beta: float = -1.0
    confidence_trim_fraction: float = 0.10
    max_area_scale: float = MAX_ROI_AREA_SCALE
    max_extra_foreground_error: float = 2.0e-3
    calibration_max_images: int = 0
    visualization_dir: str = "artifacts/postprocess_visualizations"

    def validate(self) -> None:
        if self.connectivity not in {4, 8}:
            raise ValueError("postprocess connectivity 必须为4或8")
        if self.min_candidate_area < 0:
            raise ValueError("min_candidate_area 不能为负数；0表示自动校准")
        if self.confidence_statistic not in {
            "auto", "mean", "median", "upper_quartile", "trimmed_mean"
        }:
            raise ValueError("不支持的 component confidence statistic")
        if not (
            math.isclose(self.confidence_expansion_threshold, -1.0)
            or 0.0 <= self.confidence_expansion_threshold < 1.0
        ):
            raise ValueError("confidence_expansion_threshold 必须位于 [0,1)；-1表示自动校准")
        if not (
            math.isclose(self.confidence_expansion_beta, -1.0)
            or self.confidence_expansion_beta > 0.0
        ):
            raise ValueError("confidence_expansion_beta 必须 >0；-1表示自动校准")
        if not 0.0 <= self.confidence_trim_fraction < 0.5:
            raise ValueError("confidence_trim_fraction 必须位于 [0,0.5)")
        if not math.isclose(
            self.max_area_scale, MAX_ROI_AREA_SCALE,
            rel_tol=0.0, abs_tol=1.0e-12,
        ):
            raise ValueError(f"max_area_scale 必须固定为 {MAX_ROI_AREA_SCALE:.2f}")
        if self.max_extra_foreground_error < 0:
            raise ValueError("max_extra_foreground_error 不能为负数")
        if self.calibration_max_images < 0:
            raise ValueError("calibration_max_images 不能为负数")

    def is_frozen(self) -> bool:
        return (
            self.min_candidate_area > 0
            and self.confidence_statistic != "auto"
            and 0.0 <= self.confidence_expansion_threshold < 1.0
            and self.confidence_expansion_beta > 0.0
        )


@dataclass
class BackgroundPriorConfig:
    """Diagnostic-only small-target/domain prior; never forces a deletion quota.

    ``near_zero_safe_background_ratio`` only marks failure cases.
    ``small_target_quantile`` selects the low-foreground-area positive-image subset
    from the evaluated split using GT. Neither value changes pixel decisions.
    """

    enabled: bool = True
    near_zero_safe_background_ratio: float = 0.01
    small_target_quantile: float = 0.25
    max_failure_examples: int = 20

    def validate(self) -> None:
        if not 0.0 <= self.near_zero_safe_background_ratio <= 1.0:
            raise ValueError("near_zero_safe_background_ratio 必须位于 [0,1]")
        if not 0.0 < self.small_target_quantile <= 1.0:
            raise ValueError("small_target_quantile 必须位于 (0,1]")
        if self.max_failure_examples < 0:
            raise ValueError("max_failure_examples 不能为负数")


def _ratio_distribution(values: Sequence[float]) -> dict:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return {
            "count": 0, "mean": None, "median": None, "p1": None,
            "p5": None, "p10": None, "p25": None, "min": None, "max": None,
        }
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p1": float(np.quantile(array, 0.01)),
        "p5": float(np.quantile(array, 0.05)),
        "p10": float(np.quantile(array, 0.10)),
        "p25": float(np.quantile(array, 0.25)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def _subset_metrics_from_image_records(records: Sequence[dict]) -> dict:
    if not records:
        return {
            "images": 0,
            "foreground_preservation_recall": None,
            "foreground_to_background_error": None,
            "background_removal_rate": None,
            "safe_background_ratio_distribution": _ratio_distribution([]),
            "zero_removal_image_count": 0,
            "zero_removal_image_rate": 0.0,
        }
    fg_total = sum(int(row["foreground_pixels"]) for row in records)
    fg_removed = sum(int(row["foreground_removed"]) for row in records)
    bg_total = sum(int(row["background_pixels"]) for row in records)
    bg_removed = sum(int(row["background_removed"]) for row in records)
    error = fg_removed / max(1, fg_total)
    zero = sum(float(row["safe_background_ratio"]) <= 0.0 for row in records)
    return {
        "images": len(records),
        "foreground_preservation_recall": 1.0 - error,
        "foreground_to_background_error": error,
        "background_removal_rate": bg_removed / max(1, bg_total),
        "safe_background_ratio_distribution": _ratio_distribution(
            [float(row["safe_background_ratio"]) for row in records]
        ),
        "zero_removal_image_count": int(zero),
        "zero_removal_image_rate": zero / max(1, len(records)),
    }


@dataclass
class PrototypeState:
    vectors: object
    radii: object
    occupancy: object
    variance: object
    contamination_count: int = 0
    source_feature_count: int = 0

    def to(self, device) -> "PrototypeState":
        require_torch()
        return PrototypeState(
            vectors=self.vectors.to(device),
            radii=self.radii.to(device),
            occupancy=self.occupancy.to(device),
            variance=self.variance.to(device),
            contamination_count=int(self.contamination_count),
            source_feature_count=int(self.source_feature_count),
        )

    def cpu_dict(self) -> dict:
        return {
            "vectors": self.vectors.detach().cpu(),
            "radii": self.radii.detach().cpu(),
            "occupancy": self.occupancy.detach().cpu(),
            "variance": self.variance.detach().cpu(),
            "contamination_count": int(self.contamination_count),
            "source_feature_count": int(self.source_feature_count),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "PrototypeState":
        return cls(**payload)


def clone_prototype_state(state: PrototypeState | None) -> PrototypeState | None:
    if state is None:
        return None
    return PrototypeState(
        vectors=state.vectors.detach().clone(),
        radii=state.radii.detach().clone(),
        occupancy=state.occupancy.detach().clone(),
        variance=state.variance.detach().clone(),
        contamination_count=int(state.contamination_count),
        source_feature_count=int(state.source_feature_count),
    )


def stabilize_prototypes_ema(
    previous: PrototypeState | None,
    fresh: PrototypeState,
    momentum: float,
) -> tuple[PrototypeState, dict]:
    """Align fresh KMeans centroids to the previous set, then apply EMA.

    This is train-only stabilization. Deployment still receives the same
    compressed prototype tensors and therefore has no extra inference step.
    """
    if previous is None or momentum <= 0.0:
        return fresh, {
            "applied": False,
            "reason": "no_previous_prototype" if previous is None else "momentum_zero",
            "momentum": float(momentum),
        }
    old_v = F.normalize(previous.vectors.detach().float(), dim=1)
    fresh_v = F.normalize(fresh.vectors.detach().float(), dim=1)
    if old_v.shape != fresh_v.shape:
        return fresh, {
            "applied": False,
            "reason": f"shape_changed:{tuple(old_v.shape)}->{tuple(fresh_v.shape)}",
            "momentum": float(momentum),
        }
    k = int(old_v.shape[0])
    similarity = old_v @ fresh_v.T
    order = torch.argsort(similarity.reshape(-1), descending=True).detach().cpu().tolist()
    old_taken: set[int] = set()
    fresh_taken: set[int] = set()
    assignment = [-1] * k
    for flat in order:
        old_index = int(flat // k)
        fresh_index = int(flat % k)
        if old_index in old_taken or fresh_index in fresh_taken:
            continue
        assignment[old_index] = fresh_index
        old_taken.add(old_index)
        fresh_taken.add(fresh_index)
        if len(old_taken) == k:
            break
    if any(index < 0 for index in assignment):
        raise RuntimeError("prototype one-to-one matching 未覆盖全部 centroid")
    index = torch.tensor(assignment, device=fresh_v.device, dtype=torch.long)
    aligned_v = fresh_v[index]
    aligned_r = fresh.radii.detach().float()[index]
    aligned_o = fresh.occupancy.detach().float()[index]
    aligned_var = fresh.variance.detach().float()[index]
    m = float(momentum)
    vectors = F.normalize(m * old_v + (1.0 - m) * aligned_v, dim=1, eps=1e-6)
    radii = m * previous.radii.detach().float() + (1.0 - m) * aligned_r
    occupancy = torch.round(
        m * previous.occupancy.detach().float() + (1.0 - m) * aligned_o
    ).long().clamp_min(1)
    variance = (
        m * previous.variance.detach().float() + (1.0 - m) * aligned_var
    ).clamp_min(0.0)
    matched = similarity[
        torch.arange(k, device=similarity.device), index
    ].detach().float()
    stabilized_similarity = (old_v * vectors).sum(dim=1).detach().float()
    result = PrototypeState(
        vectors=vectors,
        radii=radii,
        occupancy=occupancy,
        variance=variance,
        contamination_count=int(fresh.contamination_count),
        source_feature_count=int(fresh.source_feature_count),
    )
    return result, {
        "applied": True,
        "momentum": m,
        "matched_cosine_mean": float(matched.mean().item()),
        "matched_cosine_p05": float(torch.quantile(matched, 0.05).item()),
        "matched_cosine_min": float(matched.min().item()),
        "raw_mean_cosine_drift": float((1.0 - matched).mean().item()),
        "ema_mean_cosine_drift": float((1.0 - stabilized_similarity).mean().item()),
        "raw_max_cosine_drift": float((1.0 - matched).max().item()),
        "ema_max_cosine_drift": float((1.0 - stabilized_similarity).max().item()),
    }


@dataclass
class SplitIndex:
    name: str
    root: Path
    images: list[Path]
    by_image_id: dict[str, Path]


@dataclass
class CsvInspection:
    columns: list[str]
    row_count: int
    unique_image_ids: int
    empty_annotation_rows: int
    annotated_image_ids: int
    multi_rle_image_ids: int


def is_empty_rle(value: object) -> bool:
    if value is None:
        return True
    text = str(value).strip()
    return text == "" or text.casefold() in {"nan", "none", "null", "na"}


def decode_rle(
    encoded_pixels: str,
    height: int,
    width: int,
    *,
    order: str = "F",
    one_indexed: bool = True,
) -> np.ndarray:
    """Decode alternating start/length RLE with explicit indexing and order."""
    if height <= 0 or width <= 0:
        raise ValueError("height/width 必须为正数")
    mask = np.zeros(height * width, dtype=np.uint8)
    if is_empty_rle(encoded_pixels):
        return mask.reshape((height, width), order=order).astype(bool)
    tokens = np.fromstring(str(encoded_pixels), sep=" ", dtype=np.int64)
    if tokens.size == 0 or tokens.size % 2:
        raise ValueError(f"RLE 必须由 start/length 对组成: {encoded_pixels!r}")
    starts = tokens[0::2] - (1 if one_indexed else 0)
    lengths = tokens[1::2]
    if np.any(starts < 0) or np.any(lengths <= 0):
        raise ValueError(f"RLE 包含非法 start/length: {encoded_pixels!r}")
    ends = starts + lengths
    if np.any(ends > mask.size):
        raise ValueError(
            f"RLE 越界: 最大 end={int(ends.max())}, image_size={mask.size}"
        )
    for start, end in zip(starts.tolist(), ends.tolist()):
        mask[start:end] = 1
    return mask.reshape((height, width), order=order).astype(bool)


class ForegroundGTIndex:
    """COCO GT 索引：把每个 image 的所有 bbox 标注合并为前景掩码。

    SeaDroneSee 适配版：原版读 Airbus CSV（ImageId + EncodedPixels RLE），
    这里改为读 COCO instances JSON。bbox 为 [x, y, w, h] 像素坐标（左上角），
    category 1..5 全部视为前景（category 0 "ignored" 在数据集中无标注）。
    对外接口（contains / rle_count / mask / inspect）与原版完全一致，
    训练管线其余部分无需改动。
    """

    def __init__(self, json_paths, config: DataConfig):
        config.validate()
        if isinstance(json_paths, (list, tuple)):
            paths = [Path(p) for p in json_paths]
        else:
            paths = [Path(json_paths)]
        self.json_paths = paths
        for p in paths:
            if not p.is_file():
                raise FileNotFoundError(f"GT JSON 不存在: {p}")
        self.config = config
        self.rows: dict[str, list[dict]] = defaultdict(list)
        self.image_sizes: dict[str, tuple[int, int]] = {}
        self.row_count = 0
        self.n_images = 0
        self.empty_rows = 0
        stem_keys: set[str] = set()
        for json_path in paths:
            with json_path.open("r", encoding="utf-8") as stream:
                payload = json.load(stream)
            images = payload.get("images", [])
            for image_entry in images:
                file_name = str(image_entry.get("file_name", "") or "").strip()
                raw_id = str(image_entry.get("id", "") or "").strip()
                height = int(image_entry["height"])
                width = int(image_entry["width"])
                # 同时按「文件名/文件名去扩展名/纯数字 id」三种 key 注册，
                # 与 build_split_index 的 path.name 和 COCO image_id 均可对上。
                for raw_key in {file_name, raw_id}:
                    key = self._normalize(raw_key)
                    if not key:
                        continue
                    if key not in self.image_sizes:
                        self.image_sizes[key] = (height, width)
                        self.rows.setdefault(key, [])
                    if raw_key == file_name and file_name:
                        stem_keys.add(key)
            for ann in payload.get("annotations", []):
                bbox = ann.get("bbox")
                if bbox is None or len(bbox) != 4:
                    continue
                key = self._normalize(str(ann.get("image_id", "")))
                self.rows[key].append({"bbox": [float(v) for v in bbox]})
                self.row_count += 1
        self.n_images = len(stem_keys)
        self.empty_rows = sum(
            1 for key in stem_keys if not self.rows.get(key)
        )

    @staticmethod
    def _normalize(value: str) -> str:
        text = str(value).strip()
        if not text:
            return ""
        stem = text.rsplit(".", 1)[0] if "." in text else text
        return stem.casefold()

    def inspect(self) -> CsvInspection:
        # 同一张图可能同时注册了 stem / 数字 id 两个 key，去重后统计。
        seen: set[str] = set()
        annotated_images = 0
        multi = 0
        for key, rows in self.rows.items():
            base = key
            if base in seen:
                continue
            seen.add(base)
            if not rows:
                continue
            annotated_images += 1
            if len(rows) > 1:
                multi += 1
        return CsvInspection(
            columns=["image_id", "bbox_xywh"],
            row_count=self.row_count,
            unique_image_ids=self.n_images,
            empty_annotation_rows=self.empty_rows,
            annotated_image_ids=annotated_images,
            multi_rle_image_ids=multi,
        )

    def contains(self, image_id: str) -> bool:
        return self._normalize(image_id) in self.rows

    def rle_count(self, image_id: str) -> int:
        return len(self.rows.get(self._normalize(image_id), []))

    def mask(self, image_id: str, height: int, width: int) -> np.ndarray:
        key = self._normalize(image_id)
        if key not in self.rows:
            if self.config.strict_csv_coverage:
                raise KeyError(f"图片在 GT JSON 中没有记录: {image_id}")
            return np.zeros((height, width), dtype=bool)
        union = np.zeros((height, width), dtype=bool)
        if cv2 is not None:
            canvas = np.zeros((height, width), dtype=np.uint8)
            for item in self.rows[key]:
                x, y, w, h = item["bbox"]
                x0 = max(0, min(width, int(math.floor(x))))
                y0 = max(0, min(height, int(math.floor(y))))
                x1 = max(0, min(width, int(math.ceil(x + w))))
                y1 = max(0, min(height, int(math.ceil(y + h))))
                if x1 > x0 and y1 > y0:
                    cv2.rectangle(
                        canvas, (x0, y0), (x1 - 1, y1 - 1), 1, thickness=-1
                    )
            union = canvas.astype(bool)
        else:  # 数据单测回退（无 OpenCV）
            for item in self.rows[key]:
                x, y, w, h = item["bbox"]
                x0 = max(0, min(width, int(math.floor(x))))
                y0 = max(0, min(height, int(math.floor(y))))
                x1 = max(0, min(width, int(math.ceil(x + w))))
                y1 = max(0, min(height, int(math.ceil(y + h))))
                union[y0:y1, x0:x1] = True
        return union


def list_images(root: Path) -> list[Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"图片目录不存在: {root}")
    return sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.casefold() in VALID_IMAGE_EXTENSIONS
    )


def build_split_index(name: str, root: Path) -> SplitIndex:
    images = list_images(root)
    if not images:
        raise RuntimeError(f"{name} 没有找到支持的图片: {root}")
    mapping: dict[str, Path] = {}
    for path in images:
        key = path.name.casefold()
        if key in mapping:
            raise ValueError(
                f"{name} 内存在同名图片，无法唯一映射 CSV ImageId: "
                f"{mapping[key]} 与 {path}"
            )
        mapping[key] = path
    return SplitIndex(name=name, root=root, images=images, by_image_id=mapping)


def hardlink_or_copy(src: Path, dst: Path) -> None:
    """Prefer a hard link; fall back to a full copy when the filesystem forbids it."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def prepare_target_only_split(
    csv_path: Path,
    source_dir: Path,
    out_root: Path,
    seed: int = SPLIT_SEED,
    train_ratio: float = SPLIT_TRAIN_RATIO,
    val_ratio: float = SPLIT_VAL_RATIO,
) -> dict:
    """Build (once) the target-only 7:2:1 train/val/test image directories.

    Only images that appear in ``source_dir`` AND have a non-empty GT RLE in the
    Airbus CSV are kept, then split exactly like ``prepare_owrt_data.py`` (sort
    stems, shuffle with the fixed seed, ``int(n * 0.7)`` / ``int(n * 0.2)`` /
    remainder).  The directories are materialised with hard links so the rest of
    the pipeline (``build_split_index`` and friends) needs no change.  Rebuilding
    is skipped when a manifest records an identical build.
    """
    # Stream the CSV instead of materialising a ForegroundGTIndex (which holds
    # every RLE string): we only need the set of target-only stems.
    target_stems: set[str] = set()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            image_id = str(row.get("ImageId", "") or "").strip()
            rle = str(row.get("EncodedPixels", "") or "").strip()
            if image_id and not is_empty_rle(rle):
                target_stems.add(image_id.rsplit(".", 1)[0].casefold())

    # Flat scan of the source directory, keeping only the files whose stem is
    # target-only.  This avoids materialising a sorted list of every image.
    if not source_dir.is_dir():
        raise FileNotFoundError(f"图片目录不存在: {source_dir}")
    by_stem: dict[str, Path] = {}
    with os.scandir(source_dir) as entries:
        for entry in entries:
            if not entry.is_file():
                continue
            path = Path(entry.path)
            if path.suffix.casefold() not in VALID_IMAGE_EXTENSIONS:
                continue
            stem = path.stem.casefold()
            if stem in target_stems:
                by_stem[stem] = path

    paired = sorted(target_stems & set(by_stem))
    rng = random.Random(seed)
    rng.shuffle(paired)
    n = len(paired)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    split_stems = {
        "train": paired[:n_train],
        "val": paired[n_train:n_train + n_val],
        "test": paired[n_train + n_val:],
    }
    counts = {name: len(stems) for name, stems in split_stems.items()}

    manifest_path = out_root / "split_manifest.json"
    manifest = {
        "csv": str(csv_path.resolve()),
        "source_dir": str(source_dir.resolve()),
        "seed": seed,
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "total": n,
        "counts": counts,
    }

    def _image_count(directory: Path) -> int:
        return sum(
            1
            for path in directory.iterdir()
            if path.is_file() and path.suffix.casefold() in VALID_IMAGE_EXTENSIONS
        )

    def _ready() -> bool:
        try:
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        if previous.get("seed") != seed or previous.get("counts") != counts:
            return False
        return all(
            (out_root / name).is_dir() and _image_count(out_root / name) == counts[name]
            for name in counts
        )

    if _ready():
        return {
            "train": out_root / "train",
            "val": out_root / "val",
            "test": out_root / "test",
            "counts": counts,
            "total": n,
        }

    for name in ("train", "val", "test"):
        target_dir = out_root / name
        if target_dir.exists():
            shutil.rmtree(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
    for name, stems in split_stems.items():
        target_dir = out_root / name
        for stem in stems:
            source = by_stem[stem.casefold()]
            hardlink_or_copy(source, target_dir / source.name)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[目标划分] 有目标图像 {n} 张 -> train {counts['train']}, "
        f"val {counts['val']}, test {counts['test']}（已写入 {out_root}）",
        flush=True,
    )
    return {
        "train": out_root / "train",
        "val": out_root / "val",
        "test": out_root / "test",
        "counts": counts,
        "total": n,
    }


def _sha256(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def build_bloom_filter(
    values: Iterable[str], bit_count: int = 4_194_304, hash_count: int = 5
) -> dict:
    """Compact split-leakage guard suitable for a lightweight checkpoint."""
    bit_count = max(1024, int(bit_count))
    hash_count = max(1, int(hash_count))
    storage = bytearray((bit_count + 7) // 8)
    item_count = 0
    for value in values:
        digest = hashlib.sha256(value.encode("utf-8")).digest()
        first = int.from_bytes(digest[:8], "little")
        second = int.from_bytes(digest[8:16], "little") | 1
        for index in range(hash_count):
            position = (first + index * second) % bit_count
            storage[position >> 3] |= 1 << (position & 7)
        item_count += 1
    return {
        "bits": bytes(storage),
        "bit_count": bit_count,
        "hash_count": hash_count,
        "item_count": item_count,
    }


def bloom_filter_contains(bloom: dict, value: str) -> bool:
    storage = bloom["bits"]
    bit_count = int(bloom["bit_count"])
    hash_count = int(bloom["hash_count"])
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    first = int.from_bytes(digest[:8], "little")
    second = int.from_bytes(digest[8:16], "little") | 1
    for index in range(hash_count):
        position = (first + index * second) % bit_count
        if not (storage[position >> 3] & (1 << (position & 7))):
            return False
    return True


def assert_disjoint_splits(
    splits: Sequence[SplitIndex], verify_content: bool = True
) -> None:
    """Reject same ImageId and renamed byte-identical files across splits."""
    for left_index, left in enumerate(splits):
        for right in splits[left_index + 1:]:
            duplicate_names = set(left.by_image_id).intersection(right.by_image_id)
            if duplicate_names:
                sample = sorted(duplicate_names)[:5]
                raise ValueError(
                    f"数据泄漏: {left.name}/{right.name} 有同名 ImageId: {sample}"
                )
    if not verify_content:
        return
    by_size: dict[int, list[tuple[str, Path]]] = defaultdict(list)
    for split in splits:
        for path in split.images:
            by_size[path.stat().st_size].append((split.name, path))
    for candidates in by_size.values():
        split_names = {name for name, _ in candidates}
        if len(candidates) < 2 or len(split_names) < 2:
            continue
        by_digest: dict[str, list[tuple[str, Path]]] = defaultdict(list)
        for name, path in candidates:
            by_digest[_sha256(path)].append((name, path))
        for digest, matches in by_digest.items():
            if len({name for name, _ in matches}) > 1:
                details = "; ".join(f"{name}:{path}" for name, path in matches[:5])
                raise ValueError(
                    f"数据泄漏: 跨 split 存在字节相同图片 sha256={digest[:12]}: "
                    f"{details}"
                )


def verify_csv_coverage(gt: ForegroundGTIndex, splits: Sequence[SplitIndex]) -> None:
    missing = [
        f"{split.name}:{path.name}"
        for split in splits
        for path in split.images
        if not gt.contains(path.name)
    ]
    if missing and gt.config.strict_csv_coverage:
        raise ValueError(
            f"共有 {len(missing)} 张 split 图片在 CSV 中缺失；示例={missing[:8]}"
        )


def safety_margin_radius(
    height: int,
    width: int,
    patch_size: int,
    feature_stride: int,
    config: DataConfig,
) -> int:
    """Scale-aware radius tied to image, crop and feature geometry."""
    diagonal_component = int(round(math.hypot(height, width) * config.margin_image_ratio))
    patch_component = int(round(patch_size * config.margin_patch_ratio))
    stride_component = int(math.ceil(feature_stride / 2))
    radius = max(
        config.margin_min_pixels,
        diagonal_component,
        patch_component,
        stride_component,
    )
    return min(config.margin_max_pixels, radius)


def build_exclusion_masks(
    foreground_gt: np.ndarray,
    radius: int,
) -> tuple[np.ndarray, np.ndarray]:
    require_cv2()
    foreground = np.asarray(foreground_gt, dtype=bool)
    if radius <= 0 or not foreground.any():
        exclusion = foreground.copy()
    else:
        diameter = 2 * int(radius) + 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (diameter, diameter)
        )
        exclusion = cv2.dilate(
            foreground.astype(np.uint8), kernel, iterations=1
        ).astype(bool)
    safe_background = ~exclusion
    if np.any(safe_background & foreground):
        raise AssertionError("Safety invariant violated: foreground entered safe_background")
    return exclusion, safe_background


def inspect_and_verify_data(
    gt_json_paths,
    train_dir: Path,
    val_dir: Path,
    test_dir: Path,
    data_config: DataConfig,
) -> tuple[ForegroundGTIndex, list[SplitIndex], dict]:
    """Inspect all splits while requiring GT only for train/val.

    Test remains hidden-label data: dimensions and leakage are inspected, but no
    foreground mask is requested and no test GT statistics are computed.
    """
    require_cv2()
    gt = ForegroundGTIndex(gt_json_paths, data_config)
    train_split = build_split_index("train", train_dir)
    val_split = build_split_index("val", val_dir)
    test_split = build_split_index("test", test_dir)
    splits = [train_split, val_split, test_split]
    assert_disjoint_splits(splits, verify_content=data_config.verify_content_leakage)
    verify_csv_coverage(gt, [train_split, val_split])
    split_details: dict[str, dict] = {}
    for split in splits:
        dimensions: Counter[tuple[int, int]] = Counter()
        if split.name == "test":
            for path in split.images:
                image = imread_unicode(path)
                height, width = image.shape[:2]
                dimensions[(height, width)] += 1
            split_details[split.name] = {
                "root": str(split.root),
                "images": len(split.images),
                "dimensions_hw": {
                    f"{height}x{width}": count
                    for (height, width), count in sorted(dimensions.items())
                },
                "gt_available": False,
                "csv_coverage_required": False,
                "positive_images": None,
                "no_target_images": None,
                "multi_rle_images": None,
                "small_target_images_area_le_0.1pct": None,
                "foreground_pixel_fraction": None,
            }
            continue

        no_target = 0
        positive = 0
        multi_rle = 0
        small_target = 0
        foreground_pixels = 0
        total_pixels = 0
        for path in split.images:
            image = imread_unicode(path)
            height, width = image.shape[:2]
            dimensions[(height, width)] += 1
            foreground = gt.mask(path.name, height, width)
            area = int(foreground.sum())
            foreground_pixels += area
            total_pixels += height * width
            if area:
                positive += 1
                if area / max(1, height * width) <= 0.001:
                    small_target += 1
            else:
                no_target += 1
            multi_rle += int(gt.rle_count(path.name) > 1)
        split_details[split.name] = {
            "root": str(split.root),
            "images": len(split.images),
            "dimensions_hw": {
                f"{height}x{width}": count
                for (height, width), count in sorted(dimensions.items())
            },
            "gt_available": True,
            "csv_coverage_required": True,
            "positive_images": positive,
            "no_target_images": no_target,
            "multi_rle_images": multi_rle,
            "small_target_images_area_le_0.1pct": small_target,
            "foreground_pixel_fraction": foreground_pixels / max(1, total_pixels),
        }
    inspection = asdict(gt.inspect())
    report = {
        "gt_json": [str(Path(p)) for p in gt.json_paths],
        "gt_inspection": inspection,
        "gt_contract": {
            "format": "COCO instances JSON",
            "bbox": "[x, y, w, h] pixel coords, top-left origin",
            "foreground_categories": [1, 2, 3, 4, 5],
            "union_multiple_boxes": True,
            "empty_annotation_means_full_background": True,
        },
        "splits": split_details,
        "test_policy": "hidden_labels_not_required_and_not_read",
        "leakage_check": {
            "filename": "passed",
            "byte_identity": "passed" if data_config.verify_content_leakage else "disabled",
        },
    }
    return gt, splits, report


def save_sanity_visualizations(
    gt: ForegroundGTIndex,
    splits: Sequence[SplitIndex],
    output_dir: Path,
    data_config: DataConfig,
    feature_stride: int = 4,
    patch_size: int = 384,
) -> list[dict]:
    """Save no-target, multi-target, smallest-target and regular examples."""
    require_cv2()
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[dict] = []
    for split in splits:
        for path in split.images:
            bgr = imread_unicode(path)
            h, w = bgr.shape[:2]
            mask = gt.mask(path.name, h, w)
            candidates.append({
                "split": split.name,
                "path": path,
                "shape": (h, w),
                "area": int(mask.sum()),
                "rle_count": gt.rle_count(path.name),
            })
    selected: list[tuple[str, dict]] = []
    no_target = next((x for x in candidates if x["area"] == 0), None)
    multi = next((x for x in candidates if x["rle_count"] > 1), None)
    positive = [x for x in candidates if x["area"] > 0]
    smallest = min(positive, key=lambda x: x["area"]) if positive else None
    regular = positive[len(positive) // 2] if positive else None
    for label, item in (
        ("no_target", no_target),
        ("multi_target", multi),
        ("small_target", smallest),
        ("positive", regular),
    ):
        if item is not None and all(item["path"] != old[1]["path"] for old in selected):
            selected.append((label, item))

    manifest: list[dict] = []
    for label, item in selected:
        image = imread_unicode(item["path"])
        h, w = image.shape[:2]
        mask = gt.mask(item["path"].name, h, w)
        radius = safety_margin_radius(h, w, patch_size, feature_stride, data_config)
        exclusion, _ = build_exclusion_masks(mask, radius)
        overlay = image.copy()
        red = np.zeros_like(image)
        red[:, :, 2] = 255
        yellow = np.zeros_like(image)
        yellow[:, :, 1:] = 255
        margin_only = exclusion & ~mask
        overlay[margin_only] = (
            0.55 * overlay[margin_only] + 0.45 * yellow[margin_only]
        ).astype(np.uint8)
        overlay[mask] = (
            0.35 * overlay[mask] + 0.65 * red[mask]
        ).astype(np.uint8)
        canvas = np.concatenate([image, overlay], axis=1)
        out_path = output_dir / f"{label}__{item['split']}__{item['path'].stem}.png"
        imwrite_unicode(out_path, canvas)
        manifest.append({
            "kind": label,
            "split": item["split"],
            "image": str(item["path"]),
            "output": str(out_path),
            "shape_hw": [h, w],
            "foreground_pixels": item["area"],
            "rle_count": item["rle_count"],
            "safety_margin_radius": radius,
        })
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


if nn is not None:
    class DepthwiseSeparableConv(nn.Module):
        def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    in_channels,
                    kernel_size=3,
                    stride=stride,
                    padding=1,
                    groups=in_channels,
                    bias=False,
                ),
                nn.BatchNorm2d(in_channels),
                nn.SiLU(inplace=True),
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.SiLU(inplace=True),
            )

        def forward(self, value):
            return self.block(value)


    class SafeBackgroundNet(nn.Module):
        """Small encoder-decoder with stride-4 embeddings and two safety heads."""

        def __init__(self, width: int = 16, embedding_dim: int = 16):
            super().__init__()
            self.width = int(width)
            self.embedding_dim = int(embedding_dim)
            w = self.width
            self.stem = nn.Sequential(
                nn.Conv2d(3, w, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(w),
                nn.SiLU(inplace=True),
            )
            self.enc1 = DepthwiseSeparableConv(w, 2 * w, stride=2)
            self.enc2 = DepthwiseSeparableConv(2 * w, 3 * w, stride=1)
            self.bottleneck = nn.Sequential(
                DepthwiseSeparableConv(3 * w, 3 * w),
                DepthwiseSeparableConv(3 * w, 3 * w),
            )
            self.embedding_head = nn.Conv2d(3 * w, embedding_dim, 1, bias=False)
            self.fuse1 = DepthwiseSeparableConv(5 * w, 2 * w)
            self.fuse0 = DepthwiseSeparableConv(3 * w, w)
            # foreground_logit is a high-recall veto. background_logit is the
            # distilled fast path and is never allowed to override the veto.
            self.foreground_head = nn.Conv2d(w, 1, 1)
            self.background_head = nn.Conv2d(w, 1, 1)

        def forward(self, image):
            output_size = image.shape[-2:]
            full = self.stem(image)
            half = self.enc1(full)
            quarter = self.bottleneck(self.enc2(half))
            embedding = F.normalize(self.embedding_head(quarter), dim=1, eps=1e-6)
            decoded = self.fuse1(torch.cat([quarter, half], dim=1))
            decoded = F.interpolate(
                decoded, size=full.shape[-2:], mode="bilinear", align_corners=False
            )
            decoded = self.fuse0(torch.cat([decoded, full], dim=1))
            foreground_logit = F.interpolate(
                self.foreground_head(decoded),
                size=output_size,
                mode="bilinear",
                align_corners=False,
            )
            background_logit = F.interpolate(
                self.background_head(decoded),
                size=output_size,
                mode="bilinear",
                align_corners=False,
            )
            return {
                "embedding": embedding,
                "foreground_logit": foreground_logit,
                "background_logit": background_logit,
            }


class ForegroundPatchDataset(Dataset):
    """Patch dataset with cached union masks and target-aware sampling."""

    def __init__(
        self,
        split: SplitIndex,
        gt: ForegroundGTIndex,
        data_config: DataConfig,
        model_config: ModelConfig,
        train_config: TrainConfig,
        training: bool,
    ):
        require_torch()
        require_cv2()
        self.split = split
        self.gt = gt
        self.data_config = data_config
        self.model_config = model_config
        self.train_config = train_config
        self.training = bool(training)
        self.patch_size = int(train_config.patch_size)
        self.patches_per_image = (
            int(train_config.patches_per_image) if self.training else 1
        )
        self._mask_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def __len__(self) -> int:
        return len(self.split.images)

    def _masks(
        self, image_path: Path, height: int, width: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = image_path.name.casefold()
        cached = self._mask_cache.get(key)
        if cached is not None and cached[0].shape == (height, width):
            return cached
        foreground = self.gt.mask(image_path.name, height, width)
        radius = safety_margin_radius(
            height,
            width,
            self.patch_size,
            self.model_config.feature_stride,
            self.data_config,
        )
        exclusion, safe = build_exclusion_masks(foreground, radius)
        result = (foreground, exclusion, safe)
        # Bound per-worker memory; masks are cheap to rebuild and never decoded
        # again within a normal sequential validation pass.
        if len(self._mask_cache) >= 32:
            self._mask_cache.pop(next(iter(self._mask_cache)))
        self._mask_cache[key] = result
        return result

    @staticmethod
    def _pad(
        image: np.ndarray,
        masks: tuple[np.ndarray, np.ndarray, np.ndarray],
        size: int,
    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        h, w = image.shape[:2]
        bottom = max(0, size - h)
        right = max(0, size - w)
        if bottom == 0 and right == 0:
            return image, masks
        image = cv2.copyMakeBorder(
            image, 0, bottom, 0, right, cv2.BORDER_REPLICATE
        )
        padded = tuple(
            np.pad(mask, ((0, bottom), (0, right)), constant_values=False)
            for mask in masks
        )
        # Padding is not observed data and is therefore never safe background.
        padded = (padded[0], padded[1], padded[2])
        return image, padded

    def _one_patch(
        self,
        image: np.ndarray,
        masks: tuple[np.ndarray, np.ndarray, np.ndarray],
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        foreground, exclusion, safe = masks
        image, (foreground, exclusion, safe) = self._pad(
            image, (foreground, exclusion, safe), self.patch_size
        )
        h, w = image.shape[:2]
        ps = self.patch_size
        foreground_yx = np.argwhere(foreground)
        if self.training and foreground_yx.size and rng.random() < 0.70:
            cy, cx = foreground_yx[int(rng.integers(len(foreground_yx)))]
            jitter = max(1, ps // 5)
            cy += int(rng.integers(-jitter, jitter + 1))
            cx += int(rng.integers(-jitter, jitter + 1))
            y0 = int(np.clip(cy - ps // 2, 0, h - ps))
            x0 = int(np.clip(cx - ps // 2, 0, w - ps))
        else:
            y0 = int(rng.integers(0, h - ps + 1)) if h > ps else 0
            x0 = int(rng.integers(0, w - ps + 1)) if w > ps else 0
        ys, xs = slice(y0, y0 + ps), slice(x0, x0 + ps)
        crop_image = image[ys, xs]
        crop_masks = (foreground[ys, xs], exclusion[ys, xs], safe[ys, xs])
        if self.training and rng.random() < 0.5:
            crop_image = crop_image[:, ::-1]
            crop_masks = tuple(mask[:, ::-1] for mask in crop_masks)
        if self.training and rng.random() < 0.5:
            crop_image = crop_image[::-1, :]
            crop_masks = tuple(mask[::-1, :] for mask in crop_masks)
        return crop_image, crop_masks

    def __getitem__(self, index: int) -> dict[str, object]:
        image_path = self.split.images[index]
        bgr = imread_unicode(image_path)
        h, w = bgr.shape[:2]
        masks = self._masks(image_path, h, w)
        rng = np.random.default_rng(
            None if self.training else RANDOM_SEED + int(index)
        )
        fields: dict[str, list] = {
            "image": [], "foreground": [], "exclusion": [], "safe_background": []
        }
        for _ in range(self.patches_per_image):
            crop, crop_masks = self._one_patch(bgr, masks, rng)
            # Keep worker-side tensors compact.  uint8 uses 1/4 of the transfer
            # bandwidth of float32; conversion/normalization happens on GPU after
            # the pinned-memory non-blocking copy.
            rgb = np.ascontiguousarray(crop[:, :, ::-1].transpose(2, 0, 1))
            fields["image"].append(torch.from_numpy(rgb))
            for name, mask in zip(
                ("foreground", "exclusion", "safe_background"), crop_masks
            ):
                fields[name].append(
                    torch.from_numpy(np.ascontiguousarray(mask, dtype=np.uint8))
                    .unsqueeze(0)
                )
        result = {name: torch.stack(values) for name, values in fields.items()}
        result["image_id"] = image_path.name
        return result


def seed_loader_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = int(torch.initial_seed() % (2 ** 32))
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    # Many Windows DataLoader processes each spawning their own OpenCV/Torch
    # thread pool causes heavy oversubscription on hybrid CPUs.
    if cv2 is not None:
        try:
            cv2.setNumThreads(1)
        except Exception:
            pass
    try:
        torch.set_num_threads(1)
    except Exception:
        pass


def flatten_patch_batch(batch: dict, device, channels_last: bool) -> dict:
    result = {}
    for name, value in batch.items():
        if not torch.is_tensor(value):
            continue
        moved = value.flatten(0, 1).to(device, non_blocking=True)
        if name == "image":
            moved = moved.to(dtype=torch.float32).mul_(1.0 / 255.0)
            if channels_last:
                moved = moved.contiguous(memory_format=torch.channels_last)
        else:
            # Loss functions expect floating masks; convert after H2D so the PCIe
            # copy stays compact.
            moved = moved.to(dtype=torch.float32)
        result[name] = moved
    return result


def downsample_masks_for_features(
    foreground: object,
    safe_background: object,
    feature_size: tuple[int, int],
) -> tuple[object, object]:
    """Conservative feature masks: any foreground wins; all pixels required safe."""
    require_torch()
    foreground_fraction = F.adaptive_max_pool2d(foreground, feature_size)
    safe_fraction = F.adaptive_avg_pool2d(safe_background, feature_size)
    foreground_feature = foreground_fraction > 0.0
    safe_feature = safe_fraction >= (1.0 - 1e-6)
    contamination = safe_feature & foreground_feature
    if bool(contamination.any()):
        raise AssertionError(
            f"foreground contamination count={int(contamination.sum().item())}"
        )
    return foreground_feature, safe_feature


def resolve_device(requested: str):
    require_torch()
    requested = requested.strip().casefold()
    device = torch.device(
        "cuda" if requested == "auto" and torch.cuda.is_available()
        else "cpu" if requested == "auto"
        else requested
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA，但当前 PyTorch 无法访问 CUDA")
    return device


def configure_runtime(device, deterministic: bool = False) -> dict:
    require_torch()
    result = {
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
    }
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        free_bytes, total_bytes = torch.cuda.mem_get_info(index)
        result.update({
            "gpu": props.name,
            "vram_total_gib": total_bytes / 1024 ** 3,
            "vram_free_gib": free_bytes / 1024 ** 3,
            "cuda_runtime": torch.version.cuda,
            "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        })
        torch.backends.cudnn.benchmark = not deterministic
        torch.backends.cudnn.deterministic = deterministic
        try:
            torch.backends.cuda.matmul.allow_tf32 = not deterministic
            torch.backends.cudnn.allow_tf32 = not deterministic
            torch.set_float32_matmul_precision("highest" if deterministic else "high")
        except (AttributeError, RuntimeError):
            pass
    if device.type == "cuda":
        print(
            f"[Runtime] device={result['device']} | GPU={result['gpu']} | "
            f"VRAM={result['vram_free_gib']:.2f}/{result['vram_total_gib']:.2f} GiB free | "
            f"CUDA={result['cuda_runtime']} | BF16={'yes' if result['bf16_supported'] else 'no'}",
            flush=True,
        )
    else:
        print(
            f"[Runtime] device={result['device']} | torch={result['torch']}",
            flush=True,
        )
    return result


def choose_amp_dtype(device, enabled: bool):
    require_torch()
    if device.type != "cuda" or not enabled:
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def autocast_context(device, dtype):
    if dtype is None:
        from contextlib import nullcontext
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=True)


def _make_grad_scaler(device, amp_dtype):
    enabled = device.type == "cuda" and amp_dtype == torch.float16
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def model_size_parameters(model) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def prototype_similarity(embedding, prototypes: PrototypeState | None):
    require_torch()
    if prototypes is None or prototypes.vectors.numel() == 0:
        shape = (embedding.shape[0], 1, *embedding.shape[-2:])
        return torch.full(shape, -1.0, device=embedding.device, dtype=embedding.dtype)
    vectors = F.normalize(prototypes.vectors.to(dtype=embedding.dtype), dim=1)
    similarities = torch.einsum("bdhw,kd->bkhw", embedding, vectors)
    return similarities.max(dim=1, keepdim=True).values


def proto_evidence_from_similarity(similarity, temperature: float):
    # Cosine 0.55 is deliberately not enough by itself to delete a region.
    return torch.sigmoid((similarity - 0.65) / max(temperature, 1e-4))


def prototype_match_evidence(
    embedding,
    prototypes: PrototypeState | None,
    temperature: float,
):
    """Return raw max cosine and radius-aware background evidence in one GEMM."""
    if prototypes is None or prototypes.vectors.numel() == 0:
        shape = (embedding.shape[0], 1, *embedding.shape[-2:])
        raw = torch.full(shape, -1.0, device=embedding.device, dtype=embedding.dtype)
        return raw, raw.clone(), torch.zeros_like(raw)
    vectors = F.normalize(prototypes.vectors.to(dtype=embedding.dtype), dim=1)
    similarities = torch.einsum("bdhw,kd->bkhw", embedding, vectors)
    top_count = min(2, int(similarities.shape[1]))
    top_values = similarities.topk(top_count, dim=1, sorted=True).values
    raw = top_values[:, 0:1]
    secondary = top_values[:, 1:2] if top_count == 2 else raw.clone()
    radii = prototypes.radii.to(
        device=embedding.device, dtype=embedding.dtype
    ).clamp(0.01, 1.0)
    cluster_boundary = 1.0 - radii
    standardized = (
        similarities - cluster_boundary[None, :, None, None]
    ) / (radii[None, :, None, None] + max(temperature, 1e-4))
    evidence = torch.sigmoid(standardized.max(dim=1, keepdim=True).values)
    return raw, secondary, evidence


@dataclass
class InferenceMaps:
    safe_background: object
    base_background_confidence: object
    background_confidence: object
    foreground_probability: object
    prototype_similarity: object
    secondary_prototype_similarity: object
    memory_similarity: object
    complexity: object
    retrieval_used: object


def assign_autocast_safe(destination, selection, source):
    """Index-assign autocast results after explicit device/dtype normalization."""
    cast_source = source.to(
        device=destination.device,
        dtype=destination.dtype,
    )
    destination[selection] = cast_source
    return destination


def infer_tensor(
    model,
    image,
    prototypes: PrototypeState | None,
    memory: PrototypeState | None,
    model_config: ModelConfig,
    decision: DecisionConfig,
    *,
    force_retrieval: bool | None = None,
    model_output: dict | None = None,
) -> InferenceMaps:
    """Vectorized deployment path; no clustering, database or Python query loop."""
    output = model(image) if model_output is None else model_output
    embedding = output["embedding"]
    foreground_probability = torch.sigmoid(output["foreground_logit"])
    distilled_background = torch.sigmoid(output["background_logit"])
    (
        proto_similarity_low,
        secondary_proto_similarity_low,
        proto_evidence_low,
    ) = prototype_match_evidence(
        embedding, prototypes, model_config.proto_temperature
    )
    proto_evidence = F.interpolate(
        proto_evidence_low,
        size=foreground_probability.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )
    proto_similarity = F.interpolate(
        proto_similarity_low,
        size=foreground_probability.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )
    secondary_proto_similarity = F.interpolate(
        secondary_proto_similarity_low,
        size=foreground_probability.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )
    base_background = 0.55 * distilled_background + 0.45 * proto_evidence

    # Two cheap, stable signals: embedding residual and low confidence.  The
    # scalar gate is computed per image and controls optional memory retrieval.
    residual = 1.0 - proto_evidence_low.mean(dim=(1, 2, 3))
    uncertainty = (
        4.0 * distilled_background * (1.0 - distilled_background)
    ).mean(dim=(1, 2, 3))
    complexity = (0.65 * residual + 0.35 * uncertainty).clamp(0.0, 1.0)
    retrieval_used = complexity > decision.complexity_threshold
    if force_retrieval is not None:
        retrieval_used = torch.full_like(
            retrieval_used, bool(force_retrieval), dtype=torch.bool
        )

    memory_similarity_low = torch.full_like(proto_similarity_low, -1.0)
    can_retrieve = memory is not None and memory.vectors.numel() > 0
    if not can_retrieve:
        retrieval_used = torch.zeros_like(retrieval_used, dtype=torch.bool)
    if can_retrieve and bool(retrieval_used.any()):
        grid = min(
            decision.query_grid,
            int(math.floor(math.sqrt(decision.max_query_count))),
        )
        queries = F.adaptive_avg_pool2d(embedding[retrieval_used], (grid, grid))
        queries = F.normalize(queries, dim=1, eps=1e-6)
        vectors = F.normalize(
            memory.vectors.to(device=image.device, dtype=queries.dtype), dim=1
        )
        # At most grid^2 representative queries per difficult image.
        similarities = torch.einsum("bdhw,kd->bkhw", queries, vectors)
        query_max = similarities.max(dim=1, keepdim=True).values
        expanded = F.interpolate(
            query_max,
            size=embedding.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        # CUDA autocast may promote einsum/interpolate to float32 even when
        # the destination feature map is bf16/fp16. Boolean index_put_ does
        # not cast implicitly, so normalize dtype/device explicitly.
        assign_autocast_safe(
            memory_similarity_low, retrieval_used, expanded
        )
    memory_similarity = F.interpolate(
        memory_similarity_low,
        size=foreground_probability.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )
    memory_evidence = torch.sigmoid(
        (memory_similarity - decision.memory_similarity_threshold)
        / max(model_config.proto_temperature, 1e-4)
    )
    background_confidence = (
        base_background + decision.memory_weight * memory_evidence
    ).clamp(0.0, 1.0)
    # Safety invariant: foreground veto and uncertainty margin are hard requirements
    # for deletion.
    #
    # 决策改由「监督前景头」(foreground_probability)主导: 前景概率低于 veto 阈值即可判为
    # 可删背景, 不再要求 background_confidence >= BACKGROUND_THRESHOLD 这一条 stride-4
    # 背景原型距离的绝对门槛。原因: 该距离对灰水面/白浪等域内漂移段会整体偏低, 导致
    # background_confidence 卡在阈值下、整段全保留(坏图段候选率 97%+)。前景头是全分辨率
    # 监督信号, 对灰/蓝水面都稳健(目标>=0.9, 水面~0.14), 用它主导决策既更精细(全分辨率)
    # 又显式建模了「前景是什么」, 且零新增参数。
    safe_background = (
        (foreground_probability < decision.foreground_veto_threshold)
        & (
            background_confidence - foreground_probability
            >= decision.uncertainty_margin
        )
    )
    return InferenceMaps(
        safe_background=safe_background,
        base_background_confidence=base_background,
        background_confidence=background_confidence,
        foreground_probability=foreground_probability,
        prototype_similarity=proto_similarity,
        secondary_prototype_similarity=secondary_proto_similarity,
        memory_similarity=memory_similarity,
        complexity=complexity,
        retrieval_used=retrieval_used,
    )


def _masked_mean(value, mask):
    weight = mask.to(dtype=value.dtype)
    return (value * weight).sum() / weight.sum().clamp_min(1.0)


def compute_training_loss(
    output: dict,
    batch: dict,
    prototypes: PrototypeState | None,
    model_config: ModelConfig,
    train_config: TrainConfig,
    *,
    detach_components: bool = True,
) -> tuple[object, dict[str, object]]:
    foreground = batch["foreground"]
    exclusion = batch["exclusion"]
    safe_background = batch["safe_background"]
    foreground_logit = output["foreground_logit"]
    background_logit = output["background_logit"]
    supervised = foreground.bool() | safe_background.bool()

    foreground_pixels = foreground.sum().detach()
    background_pixels = safe_background.sum().detach()
    foreground_pos_weight = (
        (background_pixels + 1.0) / (foreground_pixels + 1.0)
    ).clamp(2.0, 30.0)
    foreground_bce_values = F.binary_cross_entropy_with_logits(
        foreground_logit,
        foreground,
        pos_weight=foreground_pos_weight,
        reduction="none",
    )
    foreground_bce = _masked_mean(foreground_bce_values, supervised)
    foreground_probability = torch.sigmoid(foreground_logit)
    # Tversky beta>alpha makes missed foreground substantially more expensive.
    supervision_weight = supervised.to(dtype=foreground_probability.dtype)
    true_positive = (foreground_probability * foreground * supervision_weight).sum()
    false_positive = (
        foreground_probability * (1.0 - foreground) * supervision_weight
    ).sum()
    false_negative = (
        (1.0 - foreground_probability) * foreground * supervision_weight
    ).sum()
    tversky = 1.0 - (true_positive + 1.0) / (
        true_positive + 0.30 * false_positive + 0.70 * false_negative + 1.0
    )
    foreground_loss = foreground_bce + tversky

    background_target = safe_background
    background_values = F.binary_cross_entropy_with_logits(
        background_logit, background_target, reduction="none"
    )
    # A background false-positive on GT foreground is the irreversible error.
    background_weights = torch.where(
        foreground.bool(),
        torch.full_like(background_values, train_config.hard_foreground_weight),
        torch.ones_like(background_values),
    )
    background_loss = _masked_mean(background_values * background_weights, supervised)

    prototype_loss = background_loss.new_zeros(())
    hard_foreground_count = background_loss.new_zeros(())
    if prototypes is not None and prototypes.vectors.numel() > 0:
        embedding = output["embedding"]
        foreground_feature, safe_feature = downsample_masks_for_features(
            foreground,
            safe_background,
            embedding.shape[-2:],
        )
        similarity = prototype_similarity(embedding, prototypes)
        if bool(safe_feature.any()):
            compact = F.relu(
                model_config.background_compact_margin - similarity[safe_feature]
            ).mean()
        else:
            compact = prototype_loss
        hard = similarity[foreground_feature]
        if hard.numel():
            count = max(1, int(math.ceil(
                hard.numel() * (1.0 - model_config.hard_foreground_quantile)
            )))
            hard = torch.topk(hard.flatten(), k=count, sorted=False).values
            hard_foreground_count = hard.new_tensor(float(count))
            separation = F.relu(hard - model_config.hard_foreground_margin).mean()
        else:
            separation = prototype_loss
        prototype_loss = compact + train_config.hard_foreground_weight * separation

    total = (
        train_config.foreground_loss_weight * foreground_loss
        + train_config.background_loss_weight * background_loss
        + train_config.prototype_loss_weight * prototype_loss
    )
    # exclusion is deliberately not a target. It is referenced here so a bad
    # data pipeline that overlaps safe/exclusion is caught immediately.
    if bool((safe_background.bool() & exclusion.bool()).any()):
        raise AssertionError("safe_background 与 foreground_exclusion 重叠")
    components = {
        "foreground": foreground_loss,
        "foreground_bce": foreground_bce,
        "tversky": tversky,
        "background": background_loss,
        "prototype": prototype_loss,
        "hard_foreground_count": hard_foreground_count,
    }
    if detach_components:
        components = {name: value.detach() for name, value in components.items()}
    return total, components


def task_gradient_diagnostics(
    model,
    components: dict[str, object],
    train_config: TrainConfig,
) -> dict:
    """Measure shared-backbone task gradient norms/cosines without changing .grad."""
    shared = [
        parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
        and name.startswith(("stem.", "enc1.", "enc2.", "bottleneck."))
    ]
    if not shared:
        return {"available": False, "reason": "no_shared_backbone_parameters"}
    objectives = {
        "foreground": train_config.foreground_loss_weight * components["foreground"],
        "background": train_config.background_loss_weight * components["background"],
        "prototype": train_config.prototype_loss_weight * components["prototype"],
    }
    gradients: dict[str, tuple] = {}
    norms: dict[str, float] = {}
    for name, objective in objectives.items():
        if not getattr(objective, "requires_grad", False):
            gradients[name] = tuple(None for _ in shared)
            norms[name] = 0.0
            continue
        grads = torch.autograd.grad(
            objective, shared, retain_graph=True, allow_unused=True
        )
        gradients[name] = grads
        norm_sq = sum(
            (grad.detach().float().square().sum() for grad in grads if grad is not None),
            torch.zeros((), device=objective.device),
        )
        norms[name] = float(norm_sq.sqrt().detach().cpu())

    def cosine(left: str, right: str) -> float | None:
        if norms[left] <= 0.0 or norms[right] <= 0.0:
            return None
        dot = None
        for a, b in zip(gradients[left], gradients[right]):
            if a is None or b is None:
                continue
            value = (a.detach().float() * b.detach().float()).sum()
            dot = value if dot is None else dot + value
        if dot is None:
            return None
        return float((dot / (norms[left] * norms[right] + 1e-12)).detach().cpu())

    return {
        "available": True,
        "weighted_gradient_norm": norms,
        "gradient_cosine": {
            "foreground_vs_background": cosine("foreground", "background"),
            "foreground_vs_prototype": cosine("foreground", "prototype"),
            "background_vs_prototype": cosine("background", "prototype"),
        },
        "note": "diagnostic_only_no_gradient_surgery",
    }


def collect_safe_background_features(
    model,
    loader,
    device,
    model_config: ModelConfig,
    amp_dtype,
    channels_last: bool,
    progress_interval_sec: float = 5.0,
) -> tuple[object, dict]:
    """Collect a bounded, train-only reservoir with a hard contamination check."""
    model.eval()
    chunks: list[object] = []
    source_count = 0
    contamination_count = 0
    seen = 0
    total_batches = len(loader)
    collection_started = time.perf_counter()
    last_progress = collection_started
    generator = torch.Generator(device=device)
    generator.manual_seed(RANDOM_SEED)
    with torch.inference_mode():
        for batch_index, raw_batch in enumerate(loader, start=1):
            batch = flatten_patch_batch(raw_batch, device, channels_last)
            with autocast_context(device, amp_dtype):
                embedding = model(batch["image"])["embedding"]
            foreground_feature, safe_feature = downsample_masks_for_features(
                batch["foreground"],
                batch["safe_background"],
                embedding.shape[-2:],
            )
            contamination = safe_feature & foreground_feature
            contamination_count += int(contamination.sum().item())
            candidates = embedding.permute(0, 2, 3, 1)[safe_feature[:, 0]]
            source_count += int(candidates.shape[0])
            if candidates.numel() != 0:
                take = min(
                    model_config.prototype_samples_per_batch,
                    int(candidates.shape[0]),
                )
                indices = torch.randperm(
                    candidates.shape[0], device=device, generator=generator
                )[:take]
                chunks.append(candidates[indices].float())
                seen += take
            last_progress = print_live_progress(
                "背景特征采集",
                batch_index,
                total_batches,
                collection_started,
                last_progress,
                interval_sec=progress_interval_sec,
                extra=(
                    f"reservoir={min(seen, model_config.prototype_samples):,}/"
                    f"{model_config.prototype_samples:,} | "
                    f"source={source_count:,} | contamination={contamination_count} | "
                    f"{_gpu_memory_text(device)}"
                ),
            )
            if seen >= model_config.prototype_samples:
                break
    if contamination_count != 0:
        raise AssertionError(
            f"foreground contamination count must be 0, got {contamination_count}"
        )
    if not chunks:
        raise RuntimeError("没有收集到 GT-confirmed safe background feature")
    features = torch.cat(chunks, dim=0)
    if features.shape[0] > model_config.prototype_samples:
        indices = torch.randperm(
            features.shape[0], device=device, generator=generator
        )[:model_config.prototype_samples]
        features = features[indices]
    features = F.normalize(features, dim=1, eps=1e-6)
    print(
        f"[背景特征采集] 完成 | reservoir={features.shape[0]:,} | "
        f"source={source_count:,} | foreground_contamination={contamination_count}",
        flush=True,
    )
    return features, {
        "source_feature_count": source_count,
        "reservoir_feature_count": int(features.shape[0]),
        "foreground_contamination_count": contamination_count,
    }


def gpu_spherical_kmeans(
    features,
    k: int,
    iterations: int,
    chunk_size: int = 65_536,
) -> PrototypeState:
    """GPU-friendly spherical K-means; clustering is never called at inference."""
    require_torch()
    if features.ndim != 2 or features.shape[0] < 1:
        raise ValueError("features 必须为非空 [N,D]")
    n, dim = features.shape
    k = max(1, min(int(k), int(n)))
    generator = torch.Generator(device=features.device)
    generator.manual_seed(RANDOM_SEED)
    initial = torch.randperm(n, device=features.device, generator=generator)[:k]
    centroids = features[initial].clone()
    assignments = torch.empty(n, dtype=torch.long, device=features.device)
    total_iterations = max(1, int(iterations))
    kmeans_started = time.perf_counter()
    print(
        f"[GPU聚类] 开始 spherical KMeans | features={n:,} | dim={dim} | "
        f"K={k} | max_iter={total_iterations}",
        flush=True,
    )
    for iteration in range(1, total_iterations + 1):
        sums = torch.zeros(k, dim, device=features.device, dtype=torch.float32)
        counts = torch.zeros(k, device=features.device, dtype=torch.float32)
        for start in range(0, n, chunk_size):
            chunk = features[start:start + chunk_size]
            similarity = chunk @ centroids.T
            assignment = similarity.argmax(dim=1)
            assignments[start:start + len(chunk)] = assignment
            sums.scatter_add_(0, assignment[:, None].expand(-1, dim), chunk.float())
            counts.scatter_add_(0, assignment, torch.ones_like(assignment, dtype=torch.float32))
        empty = counts == 0
        if bool(empty.any()):
            replacements = torch.randperm(
                n, device=features.device, generator=generator
            )[: int(empty.sum().item())]
            sums[empty] = features[replacements].float()
            counts[empty] = 1.0
        updated = F.normalize(sums / counts[:, None], dim=1, eps=1e-6)
        shift = (1.0 - (updated * centroids).sum(dim=1)).max()
        centroids = updated.to(dtype=features.dtype)
        shift_value = float(shift.item())
        print(
            f"[GPU聚类] iter={iteration}/{total_iterations} | "
            f"centroid_shift={shift_value:.6f} | "
            f"empty_clusters={int(empty.sum().item())} | "
            f"elapsed={_format_duration(time.perf_counter() - kmeans_started)} | "
            f"{_gpu_memory_text(features.device)}",
            flush=True,
        )
        if shift_value < 1e-4:
            print(f"[GPU聚类] 第 {iteration} 轮提前收敛。", flush=True)
            break

    distance_sums = torch.zeros(k, device=features.device, dtype=torch.float32)
    squared_sums = torch.zeros(k, device=features.device, dtype=torch.float32)
    counts = torch.zeros(k, device=features.device, dtype=torch.float32)
    for start in range(0, n, chunk_size):
        chunk = features[start:start + chunk_size]
        assignment = (chunk @ centroids.T).argmax(dim=1)
        assignments[start:start + len(chunk)] = assignment
        cosine_distance = 1.0 - (chunk * centroids[assignment]).sum(dim=1)
        counts.scatter_add_(0, assignment, torch.ones_like(cosine_distance, dtype=torch.float32))
        distance_sums.scatter_add_(0, assignment, cosine_distance.float())
        squared_sums.scatter_add_(0, assignment, cosine_distance.float().square())
    means = distance_sums / counts.clamp_min(1.0)
    variance = (squared_sums / counts.clamp_min(1.0) - means.square()).clamp_min(0.0)
    radii = (means + 2.0 * variance.sqrt()).clamp(0.01, 1.0)
    print(
        f"[GPU聚类] 完成 | elapsed="
        f"{_format_duration(time.perf_counter() - kmeans_started)}",
        flush=True,
    )
    return PrototypeState(
        vectors=centroids.float(),
        radii=radii,
        occupancy=counts.long(),
        variance=variance,
        contamination_count=0,
        source_feature_count=int(n),
    )


def prototype_diagnostics(state: PrototypeState) -> dict:
    occupancy = state.occupancy.detach().float()
    vectors = F.normalize(state.vectors.detach().float(), dim=1)
    nonempty = occupancy > 0
    if vectors.shape[0] > 1:
        matrix = vectors @ vectors.T
        matrix.fill_diagonal_(-1.0)
        max_inter = matrix.max(dim=1).values
    else:
        max_inter = torch.tensor([-1.0], device=vectors.device)
    total = occupancy.sum().clamp_min(1.0)
    probabilities = occupancy[nonempty] / total
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum()
    entropy /= math.log(max(2, int(nonempty.sum().item())))
    return {
        "k": int(vectors.shape[0]),
        "empty_clusters": int((~nonempty).sum().item()),
        "min_occupancy": int(occupancy.min().item()),
        "max_occupancy": int(occupancy.max().item()),
        "median_occupancy": float(occupancy.median().item()),
        "occupancy_entropy": float(entropy.item()),
        "mean_intra_variance": float(state.variance.float().mean().item()),
        "mean_nearest_inter_similarity": float(max_inter.mean().item()),
        "redundant_pairs_above_0_97": int((max_inter >= 0.97).sum().item()),
        "foreground_contamination_count": int(state.contamination_count),
        "source_feature_count": int(state.source_feature_count),
    }


def compress_prototypes(
    state: PrototypeState,
    max_prototypes: int,
    memory_max: int,
    merge_similarity: float,
    min_cluster_fraction: float,
) -> tuple[PrototypeState, PrototypeState | None, dict]:
    """Training-only prune/merge/farthest selection for a small checkpoint."""
    vectors = F.normalize(state.vectors.detach().float(), dim=1).cpu()
    occupancy = state.occupancy.detach().float().cpu()
    radii = state.radii.detach().float().cpu()
    variance = state.variance.detach().float().cpu()
    total = float(occupancy.sum().item())
    keep = occupancy >= max(1.0, total * min_cluster_fraction)
    candidate_indices = torch.nonzero(keep, as_tuple=False).flatten().tolist()
    candidate_indices.sort(key=lambda index: float(occupancy[index]), reverse=True)
    merged_vectors: list[object] = []
    merged_occupancy: list[float] = []
    merged_radius: list[float] = []
    merged_variance: list[float] = []
    for index in candidate_indices:
        vector = vectors[index]
        match = -1
        if merged_vectors:
            similarities = torch.stack(merged_vectors) @ vector
            best = int(similarities.argmax().item())
            if float(similarities[best].item()) >= merge_similarity:
                match = best
        if match < 0:
            merged_vectors.append(vector.clone())
            merged_occupancy.append(float(occupancy[index]))
            merged_radius.append(float(radii[index]))
            merged_variance.append(float(variance[index]))
        else:
            old_weight = merged_occupancy[match]
            new_weight = float(occupancy[index])
            merged_vectors[match] = F.normalize(
                merged_vectors[match] * old_weight + vector * new_weight,
                dim=0,
            )
            merged_occupancy[match] += new_weight
            merged_radius[match] = max(merged_radius[match], float(radii[index]))
            merged_variance[match] = max(
                merged_variance[match], float(variance[index])
            )
    if not merged_vectors:
        best = int(occupancy.argmax().item())
        merged_vectors = [vectors[best]]
        merged_occupancy = [float(occupancy[best])]
        merged_radius = [float(radii[best])]
        merged_variance = [float(variance[best])]

    merged = torch.stack(merged_vectors)
    merged_occ = torch.tensor(merged_occupancy)
    # Occupancy-first seed, then weighted farthest-first representatives.
    selected = [int(merged_occ.argmax().item())]
    remaining = set(range(len(merged_vectors))) - set(selected)
    while remaining and len(selected) < max_prototypes:
        indices = torch.tensor(sorted(remaining), dtype=torch.long)
        similarity = merged[indices] @ merged[selected].T
        nearest = similarity.max(dim=1).values
        coverage_weight = (merged_occ[indices] / merged_occ.max().clamp_min(1.0)).sqrt()
        score = (1.0 - nearest) * (0.5 + 0.5 * coverage_weight)
        chosen = int(indices[int(score.argmax().item())].item())
        selected.append(chosen)
        remaining.remove(chosen)

    def make(indices: list[int]) -> PrototypeState:
        index = torch.tensor(indices, dtype=torch.long)
        return PrototypeState(
            vectors=merged[index].contiguous(),
            radii=torch.tensor(merged_radius)[index].contiguous(),
            occupancy=merged_occ[index].long().contiguous(),
            variance=torch.tensor(merged_variance)[index].contiguous(),
            contamination_count=0,
            source_feature_count=state.source_feature_count,
        )

    deployment = make(selected)
    memory_candidates = sorted(
        remaining,
        key=lambda index: float(merged_occ[index]),
        reverse=True,
    )[:memory_max]
    memory = make(memory_candidates) if memory_candidates else None
    report = {
        "k_train": int(state.vectors.shape[0]),
        "after_prune_merge": int(merged.shape[0]),
        "k_infer": int(deployment.vectors.shape[0]),
        "memory_count": 0 if memory is None else int(memory.vectors.shape[0]),
        "deployment_occupancy_coverage": float(
            deployment.occupancy.sum().item() / max(total, 1.0)
        ),
        "contamination_count": 0,
    }
    return deployment, memory, report


def subset_prototypes(state: PrototypeState, count: int) -> PrototypeState:
    count = max(1, min(int(count), int(state.vectors.shape[0])))
    return PrototypeState(
        vectors=state.vectors[:count].contiguous(),
        radii=state.radii[:count].contiguous(),
        occupancy=state.occupancy[:count].contiguous(),
        variance=state.variance[:count].contiguous(),
        contamination_count=int(state.contamination_count),
        source_feature_count=int(state.source_feature_count),
    )


def create_loader(
    dataset,
    batch_size: int,
    num_workers: int,
    prefetch_factor: int,
    device,
    shuffle: bool,
):
    options = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        # Windows 上 pin_memory + 多进程 DataLoader 会触发 cudaHostRegister 的
        # cudaErrorAlreadyMapped（"resource already mapped"）冲突，故在 nt 上禁用。
        "pin_memory": device.type == "cuda" and os.name != "nt",
        "worker_init_fn": seed_loader_worker,
        # Stable full batches improve convolution autotuning and reduce Python
        # overhead. Only training (shuffle=True) drops the final short batch.
        "drop_last": bool(shuffle and len(dataset) >= batch_size),
    }
    if num_workers > 0:
        options.update({
            # Windows 上 persistent_workers 会让常驻 worker 跨迭代累积内存
            # （PyTorch issue #166513），改为每轮重建以避免 worker 崩溃。
            "persistent_workers": os.name != "nt",
            "prefetch_factor": prefetch_factor,
        })
    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)
    if shuffle:
        options["generator"] = generator
    return DataLoader(dataset, **options)


def resolve_num_workers(requested: int) -> int:
    if requested >= 0:
        return requested
    logical = os.cpu_count() or 4
    # Windows 上每个 DataLoader worker 都会重新 import torch 并加载 shm.dll 等
    # CUDA DLL；worker 过多会耗尽共享内存/句柄（WinError 1114 shm.dll 加载失败，
    # 或 "DataLoader worker exited unexpectedly"）。故在 nt 上把 worker 数压到 4。
    cap = 4 if os.name == "nt" else 16
    return min(cap, max(4, logical // 2))


def train_one_epoch(
    model,
    loader,
    device,
    optimizer,
    scaler,
    scheduler,
    prototypes,
    model_config: ModelConfig,
    train_config: TrainConfig,
    amp_dtype,
    channels_last: bool,
    epoch_index: int,
    total_epochs: int,
) -> dict:
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    loss_sum = torch.zeros((), device=device)
    component_sums: dict[str, object] = {}
    sample_count = 0
    batch_count = 0
    data_time = 0.0
    forward_time = 0.0
    backward_time = 0.0
    forward_events: list[tuple[object, object]] = []
    backward_events: list[tuple[object, object]] = []
    epoch_start = time.perf_counter()
    learning_rate_start = float(optimizer.param_groups[0]["lr"])
    gradient_diagnostic: dict = {}
    last_end = epoch_start
    last_progress = epoch_start
    total_batches = len(loader)
    if train_config.max_train_batches:
        total_batches = min(total_batches, train_config.max_train_batches)
    print(
        f"[训练] Epoch {epoch_index}/{total_epochs} | "
        f"共 {total_batches} batches，正在等待第一个 batch...",
        flush=True,
    )
    for raw_batch in loader:
        if train_config.max_train_batches and batch_count >= train_config.max_train_batches:
            break
        data_time += time.perf_counter() - last_end
        batch = flatten_patch_batch(raw_batch, device, channels_last)
        optimizer.zero_grad(set_to_none=True)
        stage = time.perf_counter()
        if device.type == "cuda":
            event_start = torch.cuda.Event(enable_timing=True)
            event_end = torch.cuda.Event(enable_timing=True)
            event_start.record()
        with autocast_context(device, amp_dtype):
            output = model(batch["image"])
            diagnostic_batch = (
                train_config.gradient_diagnostics
                and batch_count == 0
                and (epoch_index - 1) % max(1, train_config.gradient_diagnostic_every) == 0
            )
            loss, components = compute_training_loss(
                output, batch, prototypes, model_config, train_config,
                detach_components=not diagnostic_batch,
            )
            if diagnostic_batch:
                gradient_diagnostic = task_gradient_diagnostics(
                    model, components, train_config
                )
        if device.type == "cuda":
            event_end.record()
            forward_events.append((event_start, event_end))
        forward_time += time.perf_counter() - stage
        stage = time.perf_counter()
        if device.type == "cuda":
            event_start = torch.cuda.Event(enable_timing=True)
            event_end = torch.cuda.Event(enable_timing=True)
            event_start.record()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if device.type == "cuda":
            event_end.record()
            backward_events.append((event_start, event_end))
        backward_time += time.perf_counter() - stage
        count = int(batch["image"].shape[0])
        sample_count += count
        batch_count += 1
        loss_sum += loss.detach().float()
        for name, value in components.items():
            component_sums[name] = component_sums.get(
                name, torch.zeros((), device=device)
            ) + value.detach().float()
        last_end = time.perf_counter()
        if (
            batch_count == 1
            or batch_count >= total_batches
            or last_end - last_progress >= train_config.progress_interval_sec
        ):
            running_loss = float((loss_sum / batch_count).detach().cpu())
            speed = sample_count / max(last_end - epoch_start, 1e-9)
            extra = (
                f"loss={running_loss:.5f} | samples/s={speed:.1f} | "
                f"data={1000.0 * data_time / batch_count:.1f}ms/batch | "
                f"forward≈{1000.0 * forward_time / batch_count:.1f}ms/batch | "
                f"backward≈{1000.0 * backward_time / batch_count:.1f}ms/batch | "
                f"{_gpu_memory_text(device)}"
            )
            last_progress = print_live_progress(
                f"训练 E{epoch_index}/{total_epochs}",
                batch_count,
                total_batches,
                epoch_start,
                last_progress,
                interval_sec=train_config.progress_interval_sec,
                extra=extra,
            )
    if batch_count == 0:
        raise RuntimeError("训练 DataLoader 为空")
    scheduler.step()
    learning_rate_end = float(optimizer.param_groups[0]["lr"])
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        forward_time = sum(
            start.elapsed_time(end) for start, end in forward_events
        ) / 1000.0
        backward_time = sum(
            start.elapsed_time(end) for start, end in backward_events
        ) / 1000.0
    elapsed = time.perf_counter() - epoch_start
    result = {
        "loss": float((loss_sum / batch_count).cpu()),
        "samples": sample_count,
        "batches": batch_count,
        "samples_per_sec": sample_count / max(elapsed, 1e-9),
        "sec_per_epoch": elapsed,
        "dataloader_sec": data_time,
        "forward_sec": forward_time,
        "backward_sec": backward_time,
        "learning_rate_start": learning_rate_start,
        "learning_rate_end": learning_rate_end,
        "gradient_diagnostic": gradient_diagnostic,
        "peak_vram_mb": (
            torch.cuda.max_memory_allocated(device) / 1024 ** 2
            if device.type == "cuda" else 0.0
        ),
    }
    for name, value in component_sums.items():
        result[name] = float((value / batch_count).cpu())
    return result


def tensor_from_bgr(image: np.ndarray, device, channels_last: bool):
    rgb = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1))
    value = torch.from_numpy(rgb).unsqueeze(0).to(
        device=device,
        dtype=torch.float32,
        non_blocking=device.type == "cuda",
    )
    value.mul_(1.0 / 255.0)
    if channels_last:
        value = value.contiguous(memory_format=torch.channels_last)
    return value


def build_full_image_loss_batch(
    foreground_gt: np.ndarray,
    original_height: int,
    original_width: int,
    padded_height: int,
    padded_width: int,
    device,
    data_config: DataConfig,
    model_config: ModelConfig,
    patch_size: int,
) -> dict:
    """Create evaluation masks matching the padded inference tensor."""
    foreground = np.asarray(foreground_gt, dtype=bool)
    if foreground.shape != (original_height, original_width):
        raise ValueError(
            f"evaluation GT shape={foreground.shape}, expected="
            f"{(original_height, original_width)}"
        )
    radius = safety_margin_radius(
        original_height,
        original_width,
        patch_size,
        model_config.feature_stride,
        data_config,
    )
    exclusion, safe_background = build_exclusion_masks(foreground, radius)

    def tensor(mask: np.ndarray):
        padded = np.zeros((padded_height, padded_width), dtype=np.float32)
        padded[:original_height, :original_width] = mask.astype(
            np.float32, copy=False
        )
        return torch.from_numpy(padded).unsqueeze(0).unsqueeze(0).to(
            device=device, non_blocking=getattr(device, "type", "cpu") == "cuda"
        )

    return {
        "foreground": tensor(foreground),
        "exclusion": tensor(exclusion),
        "safe_background": tensor(safe_background),
    }


def infer_image(
    model,
    bgr: np.ndarray,
    device,
    prototypes: PrototypeState | None,
    memory: PrototypeState | None,
    model_config: ModelConfig,
    decision: DecisionConfig,
    amp_dtype,
    channels_last: bool,
    force_retrieval: bool | None = None,
    foreground_gt: np.ndarray | None = None,
    data_config: DataConfig | None = None,
    loss_patch_size: int = 384,
    loss_train_config: TrainConfig | None = None,
) -> tuple[dict[str, np.ndarray | float | bool], float]:
    """Batch=1 native-size inference; optional GT loss reuses the same forward."""
    original_h, original_w = bgr.shape[:2]
    pad_h = (-original_h) % model_config.feature_stride
    pad_w = (-original_w) % model_config.feature_stride
    if pad_h or pad_w:
        bgr = cv2.copyMakeBorder(
            bgr, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE
        )
    image = tensor_from_bgr(bgr, device, channels_last)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode(), autocast_context(device, amp_dtype):
        model_output = model(image)
        maps = infer_tensor(
            model,
            image,
            prototypes,
            memory,
            model_config,
            decision,
            force_retrieval=force_retrieval,
            model_output=model_output,
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    latency = time.perf_counter() - started

    loss_values: dict[str, float] = {}
    if foreground_gt is not None:
        if data_config is None:
            raise ValueError("计算 val/test loss 时必须提供 DataConfig")
        loss_batch = build_full_image_loss_batch(
            foreground_gt,
            original_h,
            original_w,
            int(image.shape[-2]),
            int(image.shape[-1]),
            device,
            data_config,
            model_config,
            loss_patch_size,
        )
        evaluation_train_config = loss_train_config or TrainConfig(
            patch_size=loss_patch_size
        )
        with torch.inference_mode(), autocast_context(device, amp_dtype):
            loss, loss_components = compute_training_loss(
                model_output,
                loss_batch,
                prototypes,
                model_config,
                evaluation_train_config,
            )
        loss_values["loss"] = float(loss.detach().float().cpu())
        for name, value in loss_components.items():
            loss_values[f"loss_{name}"] = float(
                value.detach().float().cpu()
            )

    def array(value) -> np.ndarray:
        return value[0, 0, :original_h, :original_w].float().cpu().numpy()

    result = {
        "safe_background": array(maps.safe_background).astype(bool),
        "base_background_confidence": array(maps.base_background_confidence),
        "background_confidence": array(maps.background_confidence),
        "foreground_probability": array(maps.foreground_probability),
        "prototype_similarity": array(maps.prototype_similarity),
        "secondary_prototype_similarity": array(
            maps.secondary_prototype_similarity
        ),
        "memory_similarity": array(maps.memory_similarity),
        "complexity": float(maps.complexity[0].float().cpu()),
        "retrieval_used": bool(maps.retrieval_used[0].cpu()),
    }
    result.update(loss_values)
    return result, latency


def _sample_for_calibration(
    maps: dict,
    foreground: np.ndarray,
    max_background: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray | float]:
    flat_foreground = foreground.reshape(-1)
    foreground_indices = np.flatnonzero(flat_foreground)
    background_indices = np.flatnonzero(~flat_foreground)
    if len(background_indices) > max_background:
        background_indices = rng.choice(
            background_indices, size=max_background, replace=False
        )
    indices = np.concatenate([foreground_indices, background_indices])
    return {
        "base": np.asarray(maps["base_background_confidence"]).reshape(-1)[indices],
        "foreground_probability": np.asarray(maps["foreground_probability"]).reshape(-1)[indices],
        "memory_similarity": np.asarray(maps["memory_similarity"]).reshape(-1)[indices],
        "prototype_similarity": np.asarray(maps["prototype_similarity"]).reshape(-1)[indices],
        "truth_foreground": flat_foreground[indices],
        "complexity": float(maps["complexity"]),
        "memory_available": bool(maps["retrieval_used"]),
    }


def collect_calibration_data(
    model,
    split: SplitIndex,
    gt: ForegroundGTIndex,
    device,
    prototypes: PrototypeState | None,
    memory: PrototypeState | None,
    model_config: ModelConfig,
    decision: DecisionConfig,
    amp_dtype,
    channels_last: bool,
    max_images: int = 0,
    # 每张图最多采样的背景像素数。默认值从 50_000 降到 10_000：在 8229 张 Val 图上，
    # 50k 会累积约 7GB 的 float32 采样数组，易触发内存不足；10k 仍提供 >8e7 个样本，
    # 校准精度足够且显著降低内存与耗时。
    max_background_per_image: int = 10_000,
    progress_label: str | None = None,
    progress_interval_sec: float = 5.0,
) -> tuple[list[dict], dict]:
    """Val-only collection; retrieval is forced to expose all candidate evidence."""
    rows: list[dict] = []
    latencies: list[float] = []
    images = split.images[:max_images] if max_images else split.images
    rng = np.random.default_rng(RANDOM_SEED)
    progress_started = time.perf_counter()
    last_progress = progress_started
    model.eval()
    for image_index, path in enumerate(images, start=1):
        bgr = imread_unicode(path)
        foreground = gt.mask(path.name, *bgr.shape[:2])
        maps, latency = infer_image(
            model,
            bgr,
            device,
            prototypes,
            memory,
            model_config,
            decision,
            amp_dtype,
            channels_last,
            force_retrieval=True,
        )
        rows.append(_sample_for_calibration(
            maps, foreground, max_background_per_image, rng
        ))
        latencies.append(latency)
        if progress_label:
            last_progress = print_live_progress(
                progress_label,
                image_index,
                len(images),
                progress_started,
                last_progress,
                interval_sec=progress_interval_sec,
                extra=(
                    f"latency={1000.0 * latency:.2f}ms | "
                    f"retrieval={'yes' if maps['retrieval_used'] else 'no'}"
                ),
            )
    if not rows:
        raise RuntimeError("validation split 为空")
    return rows, {
        "images": len(rows),
        "forced_retrieval_mean_ms": 1000.0 * statistics.mean(latencies),
    }


def _decision_counts(
    rows: Sequence[dict],
    decision: DecisionConfig,
    temperature: float,
) -> dict:
    foreground_total = 0
    foreground_removed = 0
    background_total = 0
    background_removed = 0
    hard_total = 0
    hard_removed = 0
    retrieval_images = 0
    for row in rows:
        foreground = np.asarray(row["truth_foreground"], dtype=bool)
        foreground_probability = np.asarray(row["foreground_probability"])
        base = np.asarray(row["base"])
        retrieval = (
            bool(row.get("memory_available", True))
            and float(row["complexity"]) > decision.complexity_threshold
        )
        retrieval_images += int(retrieval)
        if retrieval:
            similarity = np.asarray(row["memory_similarity"])
            memory_evidence = 1.0 / (
                1.0 + np.exp(-np.clip(
                    (similarity - decision.memory_similarity_threshold)
                    / max(temperature, 1e-4),
                    -30.0,
                    30.0,
                ))
            )
            background_confidence = np.clip(
                base + decision.memory_weight * memory_evidence, 0.0, 1.0
            )
        else:
            background_confidence = base
        safe = (
            (background_confidence >= BACKGROUND_THRESHOLD)
            & (foreground_probability < decision.foreground_veto_threshold)
            & (
                background_confidence - foreground_probability
                >= decision.uncertainty_margin
            )
        )
        background = ~foreground
        foreground_total += int(foreground.sum())
        foreground_removed += int((safe & foreground).sum())
        background_total += int(background.sum())
        background_removed += int((safe & background).sum())
        if foreground.any():
            proto = np.asarray(row["prototype_similarity"])[foreground]
            threshold = np.quantile(proto, decision.hard_foreground_quantile)
            hard = foreground & (np.asarray(row["prototype_similarity"]) >= threshold)
            hard_total += int(hard.sum())
            hard_removed += int((safe & hard).sum())
    foreground_error = foreground_removed / max(1, foreground_total)
    return {
        "foreground_pixels": foreground_total,
        "foreground_to_background_error": foreground_error,
        "foreground_preservation_recall": 1.0 - foreground_error,
        "background_pixels": background_total,
        "background_removal_rate": background_removed / max(1, background_total),
        "hard_foreground_recall": 1.0 - hard_removed / max(1, hard_total),
        "retrieval_ratio": retrieval_images / max(1, len(rows)),
    }


def _candidate_rank(metrics: dict, decision: DecisionConfig) -> tuple:
    """Strict v12 selection: FG recall >= minimum, then maximize BG removal."""
    fg_recall = float(metrics["foreground_preservation_recall"])
    bg_removal = float(metrics["background_removal_rate"])
    feasible = fg_recall >= float(decision.min_foreground_recall)
    if feasible:
        # Background removal is the only primary objective after feasibility.
        # Remaining fields are tie-breakers only for numerically equal BG removal.
        return (
            1,
            bg_removal,
            float(metrics.get("hard_foreground_recall", 0.0)),
            -float(metrics.get("loss", float("inf"))),
            fg_recall,
            -float(metrics.get("retrieval_ratio", 1.0)),
        )
    # Before any feasible model exists, retain the closest-to-feasible checkpoint.
    return (
        0,
        fg_recall,
        bg_removal,
        float(metrics.get("hard_foreground_recall", 0.0)),
        -float(metrics.get("loss", float("inf"))),
        -float(metrics.get("retrieval_ratio", 1.0)),
    )


def calibrate_decision_from_rows(
    rows: Sequence[dict],
    initial: DecisionConfig,
    temperature: float,
) -> tuple[DecisionConfig, dict]:
    """Evaluate the fixed deployment decision; no threshold search."""
    fixed = DecisionConfig(**asdict(initial))
    fixed.background_threshold = BACKGROUND_THRESHOLD
    fixed.min_foreground_recall = MIN_FOREGROUND_RECALL
    fixed.validate()
    metrics = _decision_counts(rows, fixed, temperature)
    return fixed, {
        "fixed_decision_config": asdict(fixed),
        "sampled_val_metrics": metrics,
        "selection_rule": (
            f"fixed background_threshold={BACKGROUND_THRESHOLD:.2f}; require foreground_preservation_recall"
            f">={MIN_FOREGROUND_RECALL:.3f}; among feasible candidates maximize background_removal_rate"
        ),
        "background_threshold_search": "removed",
    }


def confidence_to_area_scale(
    confidence: float,
    expansion_threshold: float,
    beta: float,
    max_area_scale: float = MAX_ROI_AREA_SCALE,
) -> tuple[float, float]:
    """Return ``(area_scale, normalized_confidence)`` with an exact dead zone."""
    c = float(np.clip(confidence, 0.0, 1.0))
    c0 = float(expansion_threshold)
    if not 0.0 <= c0 < 1.0:
        raise ValueError("expansion_threshold 必须位于 [0,1)")
    if beta <= 0.0:
        raise ValueError("beta 必须 > 0")
    if not 1.0 <= max_area_scale <= MAX_ROI_AREA_SCALE + 1.0e-12:
        raise ValueError(f"max_area_scale 必须位于 [1,{MAX_ROI_AREA_SCALE}]")
    u = float(np.clip((c - c0) / max(1.0e-12, 1.0 - c0), 0.0, 1.0))
    if c <= c0:
        return 1.0, u
    denominator = math.expm1(float(beta))
    curve = math.expm1(float(beta) * u) / denominator
    scale = 1.0 + (float(max_area_scale) - 1.0) * curve
    return float(np.clip(scale, 1.0, max_area_scale)), u


def _component_confidence(
    values: np.ndarray,
    statistic: str,
    trim_fraction: float,
) -> float:
    """Robust component-level non-background confidence; never uses max()."""
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size == 0:
        return 0.0
    array = np.clip(array[np.isfinite(array)], 0.0, 1.0)
    if array.size == 0:
        return 0.0
    if statistic == "mean":
        value = float(array.mean())
    elif statistic == "median":
        value = float(np.median(array))
    elif statistic == "upper_quartile":
        value = float(np.quantile(array, 0.75))
    elif statistic == "trimmed_mean":
        ordered = np.sort(array)
        trim = int(math.floor(ordered.size * float(trim_fraction)))
        core = ordered[trim:ordered.size - trim] if trim > 0 else ordered
        value = float(core.mean())
    else:
        raise ValueError(f"不支持的 component confidence statistic: {statistic}")
    return float(np.clip(value, 0.0, 1.0))


def _expanded_rectangle_size(
    base_width: int,
    base_height: int,
    requested_area_scale: float,
    image_width: int,
    image_height: int,
) -> tuple[int, int]:
    """Integer size closest to the base aspect ratio under the hard area cap."""
    base_width = int(base_width)
    base_height = int(base_height)
    base_area = base_width * base_height
    scale = float(np.clip(requested_area_scale, 1.0, MAX_ROI_AREA_SCALE))
    target_area = min(
        int(math.floor(base_area * scale + 1.0e-12)),
        int(math.floor(base_area * MAX_ROI_AREA_SCALE + 1.0e-12)),
    )
    max_width = min(int(image_width), target_area // max(1, base_height))
    aspect = base_width / max(1.0, float(base_height))
    best = (base_width, base_height)
    best_score = (float("inf"), float("inf"))
    for candidate_width in range(base_width, max_width + 1):
        max_height = min(int(image_height), target_area // candidate_width)
        if max_height < base_height:
            continue
        ideal_height = candidate_width / max(aspect, 1.0e-12)
        height_options = {
            base_height,
            max_height,
            int(math.floor(ideal_height)),
            int(math.ceil(ideal_height)),
            int(round(ideal_height)),
        }
        for candidate_height in height_options:
            candidate_height = max(base_height, min(max_height, candidate_height))
            area = candidate_width * candidate_height
            if area > target_area:
                continue
            candidate_aspect = candidate_width / max(1.0, float(candidate_height))
            aspect_error = abs(math.log(candidate_aspect / aspect))
            unused_area = (target_area - area) / max(1.0, float(target_area))
            # First approach the requested area, then choose the closest aspect
            # ratio among equally area-efficient integer sizes.
            score = (unused_area, aspect_error)
            if score < best_score:
                best_score = score
                best = (candidate_width, candidate_height)
    if best[0] * best[1] > base_area * MAX_ROI_AREA_SCALE + 1.0e-12:
        raise AssertionError("integer ROI expansion exceeded the 1.10x hard cap")
    return best


def _centered_rectangle(
    base_x: int,
    base_y: int,
    base_width: int,
    base_height: int,
    new_width: int,
    new_height: int,
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    center_x = float(base_x) + float(base_width) / 2.0
    center_y = float(base_y) + float(base_height) / 2.0
    x0 = int(math.floor(center_x - float(new_width) / 2.0))
    y0 = int(math.floor(center_y - float(new_height) / 2.0))
    x0 = max(0, min(x0, int(image_width) - int(new_width)))
    y0 = max(0, min(y0, int(image_height) - int(new_height)))
    x1 = x0 + int(new_width)
    y1 = y0 + int(new_height)
    if not (
        0 <= x0 <= base_x
        and 0 <= y0 <= base_y
        and x1 >= base_x + base_width
        and y1 >= base_y + base_height
        and x1 <= image_width
        and y1 <= image_height
    ):
        raise AssertionError("expanded ROI must contain its base rectangle and stay in bounds")
    return x0, y0, x1, y1


def postprocess_candidate_mask(
    raw_candidate_mask: np.ndarray,
    non_background_confidence: np.ndarray,
    config: PostProcessConfig,
) -> dict:
    """Convert retained connected components to confidence-adaptive rectangles."""
    config.validate()
    if not config.is_frozen():
        raise ValueError(
            "postprocess 参数尚未冻结：min_candidate_area、confidence statistic、"
            "c0 和 beta 必须先在 Val 上校准"
        )
    started = time.perf_counter()
    candidate = np.asarray(raw_candidate_mask, dtype=bool)
    confidence_map = np.asarray(non_background_confidence, dtype=np.float32)
    if candidate.ndim != 2:
        raise ValueError(f"candidate mask 必须为2维，实际={candidate.shape}")
    if confidence_map.shape != candidate.shape:
        raise ValueError(
            f"non-background confidence 尺寸不一致: {confidence_map.shape} != {candidate.shape}"
        )
    height, width = candidate.shape
    count, labels, stats, centroids = _connected_components_with_stats(
        candidate.astype(np.uint8), int(config.connectivity)
    )
    keep_label = np.zeros(count, dtype=bool)
    components: list[dict] = []
    removed = 0
    for label in range(1, count):
        area = int(stats[label, CC_STAT_AREA])
        # Tiny filtering happens before confidence is read or any ROI is made.
        if area < int(config.min_candidate_area):
            removed += 1
            continue
        keep_label[label] = True
        x = int(stats[label, CC_STAT_LEFT])
        y = int(stats[label, CC_STAT_TOP])
        w = int(stats[label, CC_STAT_WIDTH])
        h = int(stats[label, CC_STAT_HEIGHT])
        label_patch = labels[y:y + h, x:x + w]
        confidence_patch = confidence_map[y:y + h, x:x + w]
        component_values = confidence_patch[label_patch == label]
        component_confidence = _component_confidence(
            component_values,
            config.confidence_statistic,
            config.confidence_trim_fraction,
        )
        components.append({
            "label": label,
            "component_area": area,
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "component_confidence": component_confidence,
            "centroid_x": float(centroids[label, 0]),
            "centroid_y": float(centroids[label, 1]),
        })
    filtered = keep_label[labels]
    base_candidate = np.zeros_like(candidate, dtype=bool)
    final_candidate = np.zeros_like(candidate, dtype=bool)
    rois: list[dict] = []
    for component in components:
        base_x = int(component["x"])
        base_y = int(component["y"])
        base_width = int(component["width"])
        base_height = int(component["height"])
        base_area = int(base_width * base_height)
        base_candidate[
            base_y:base_y + base_height,
            base_x:base_x + base_width,
        ] = True
        requested_scale, normalized = confidence_to_area_scale(
            component["component_confidence"],
            config.confidence_expansion_threshold,
            config.confidence_expansion_beta,
            config.max_area_scale,
        )
        new_width, new_height = _expanded_rectangle_size(
            base_width,
            base_height,
            requested_scale,
            width,
            height,
        )
        x0, y0, x1, y1 = _centered_rectangle(
            base_x,
            base_y,
            base_width,
            base_height,
            new_width,
            new_height,
            width,
            height,
        )
        final_area = int((x1 - x0) * (y1 - y0))
        if final_area > base_area * MAX_ROI_AREA_SCALE + 1.0e-12:
            raise AssertionError("final ROI area exceeded 1.10 * base ROI area")
        final_candidate[y0:y1, x0:x1] = True
        rois.append({
            "base_x": base_x,
            "base_y": base_y,
            "base_width": base_width,
            "base_height": base_height,
            "base_area": base_area,
            "component_area": int(component["component_area"]),
            "component_confidence": float(component["component_confidence"]),
            "confidence_statistic": config.confidence_statistic,
            "expansion_threshold": float(config.confidence_expansion_threshold),
            "normalized_confidence": float(normalized),
            "requested_area_scale": float(requested_scale),
            "area_scale": final_area / max(1.0, float(base_area)),
            "final_x": int(x0),
            "final_y": int(y0),
            "final_width": int(x1 - x0),
            "final_height": int(y1 - y0),
            "final_area": final_area,
            # Compatibility aliases for existing output/diagnostic consumers.
            "x": int(x0),
            "y": int(y0),
            "width": int(x1 - x0),
            "height": int(y1 - y0),
            "x_max_exclusive": int(x1),
            "y_max_exclusive": int(y1),
            "area": final_area,
            "centroid_x": float(component["centroid_x"]),
            "centroid_y": float(component["centroid_y"]),
        })
    ratios = [float(roi["area_scale"]) for roi in rois]
    return {
        "raw_component_count": int(max(0, count - 1)),
        "tiny_component_removed_count": int(removed),
        "final_roi_count": int(len(rois)),
        "raw_candidate_pixels": int(candidate.sum()),
        "filtered_candidate_pixels": int(filtered.sum()),
        "base_roi_union_pixels": int(base_candidate.sum()),
        "final_candidate_pixels": int(final_candidate.sum()),
        "average_base_roi_area": statistics.mean(
            [roi["base_area"] for roi in rois]
        ) if rois else 0.0,
        "average_final_roi_area": statistics.mean(
            [roi["final_area"] for roi in rois]
        ) if rois else 0.0,
        "mean_area_expansion_ratio": statistics.mean(ratios) if ratios else 1.0,
        "max_area_expansion_ratio": max(ratios, default=1.0),
        "filtered_component_mask": filtered,
        "base_candidate_mask": base_candidate,
        "final_candidate_mask": final_candidate,
        "labels": labels,
        "rois": rois,
        "latency_sec": time.perf_counter() - started,
    }


def _numeric_distribution(values: Sequence[int | float]) -> dict:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return {"count": 0}
    return {
        "count": int(array.size),
        "min": float(array.min()),
        "p01": float(np.percentile(array, 1)),
        "p05": float(np.percentile(array, 5)),
        "p10": float(np.percentile(array, 10)),
        "p50": float(np.percentile(array, 50)),
        "p90": float(np.percentile(array, 90)),
        "max": float(array.max()),
    }


def _component_visualization(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int32)
    output = np.zeros((*labels.shape, 3), dtype=np.uint8)
    positive = labels > 0
    if not positive.any():
        return output
    value = labels[positive].astype(np.int64)
    output[..., 0][positive] = ((value * 53 + 29) % 223 + 32).astype(np.uint8)
    output[..., 1][positive] = ((value * 97 + 71) % 223 + 32).astype(np.uint8)
    output[..., 2][positive] = ((value * 193 + 11) % 223 + 32).astype(np.uint8)
    return output


def save_postprocess_visualizations(
    samples: dict[str, Path],
    output_dir: Path,
    model,
    gt: ForegroundGTIndex,
    device,
    prototypes: PrototypeState | None,
    memory: PrototypeState | None,
    model_config: ModelConfig,
    decision: DecisionConfig,
    postprocess_config: PostProcessConfig,
    amp_dtype,
    channels_last: bool,
) -> list[dict]:
    require_cv2()
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for case_name, path in samples.items():
        case_dir = output_dir / case_name
        case_dir.mkdir(parents=True, exist_ok=True)
        bgr = imread_unicode(path)
        maps, _ = infer_image(
            model, bgr, device, prototypes, memory, model_config,
            decision, amp_dtype, channels_last,
        )
        raw_candidate = ~np.asarray(maps["safe_background"], dtype=bool)
        post = postprocess_candidate_mask(
            raw_candidate,
            np.asarray(maps["foreground_probability"], dtype=np.float32),
            postprocess_config,
        )
        final_candidate = np.asarray(post["final_candidate_mask"], dtype=bool)
        imwrite_unicode(case_dir / "01_original.png", bgr)
        imwrite_unicode(
            case_dir / "02_raw_candidate_mask.png",
            (raw_candidate.astype(np.uint8) * 255),
        )
        imwrite_unicode(
            case_dir / "03_connected_components.png",
            _component_visualization(post["labels"]),
        )
        imwrite_unicode(
            case_dir / "04_tiny_components_removed.png",
            (np.asarray(post["filtered_component_mask"], dtype=np.uint8) * 255),
        )
        base_roi_image = bgr.copy()
        final_roi_image = bgr.copy()
        roi_image = bgr.copy()
        for roi in post["rois"]:
            base_start = (int(roi["base_x"]), int(roi["base_y"]))
            base_end = (
                int(roi["base_x"] + roi["base_width"] - 1),
                int(roi["base_y"] + roi["base_height"] - 1),
            )
            final_start = (int(roi["x"]), int(roi["y"]))
            final_end = (
                int(roi["x_max_exclusive"] - 1),
                int(roi["y_max_exclusive"] - 1),
            )
            cv2.rectangle(base_roi_image, base_start, base_end, (255, 0, 0), 1)
            cv2.rectangle(final_roi_image, final_start, final_end, (0, 255, 0), 1)
            cv2.rectangle(
                roi_image,
                base_start,
                base_end,
                (255, 0, 0),
                1,
            )
            cv2.rectangle(
                roi_image,
                final_start,
                final_end,
                (0, 255, 0),
                1,
            )
        imwrite_unicode(case_dir / "05a_base_rois_blue.png", base_roi_image)
        imwrite_unicode(case_dir / "05b_final_rois_green.png", final_roi_image)
        imwrite_unicode(case_dir / "05c_base_and_final_rois.png", roi_image)
        final_processed = np.empty_like(bgr)
        final_processed[:] = REAL_BACKGROUND_BGR
        final_processed[final_candidate] = bgr[final_candidate]
        imwrite_unicode(case_dir / "06_final_processed.png", final_processed)
        foreground = gt.mask(path.name, *bgr.shape[:2])
        metadata = {
            "case": case_name,
            "image": str(path),
            "foreground_pixels": int(foreground.sum()),
            "roi_legend_bgr": {
                "base_roi": [255, 0, 0],
                "final_roi": [0, 255, 0],
            },
            "postprocess": {
                key: value for key, value in post.items()
                if key not in {
                    "labels", "filtered_component_mask", "base_candidate_mask",
                    "final_candidate_mask",
                }
            },
        }
        (case_dir / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, default=_json_default),
            encoding="utf-8",
        )
        results.append({"case": case_name, "image": str(path), "dir": str(case_dir)})
    return results


# ---------------------------------------------------------------------------
# 校准断点缓存(SeaDroneSee 4K 适配)
# ---------------------------------------------------------------------------
# Val 校准(K 选择 / CCA 扫描 / ConfidenceROI 扫描 / 最终复核)在 3840×2160 图上
# 每张约 3~17s, 全量 1547 张的多次扫描合计 10+ 小时; 训练完成后若进程被外部
# 终止(如系统杀进程, 退出码 15), 重跑会把所有扫描全部重做。
# 这里把每个校准阶段的结果/中间累积量落盘(_calib_cache/), 重跑时按
# resume.pt 的 sha256 指纹自动续跑, 不改变任何算法与数值结果:
#   k_selection.pkl    K 选择(4 次 Val 扫描)结果
#   calib_cca.pkl      CCA min-area 扫描的逐图累积量(每 100 张快照, 支持中途续跑)
#   calib_conf.pkl     ConfidenceROI 扫描的逐图累积量(同上)
#   calib_result.pkl   calibrate_postprocessing 的最终返回
#   final_recheck.pkl  最终 Val 复核结果
# 推理输出(run_inference_directory)也支持跳过已完成的图片(见 resume_existing)。
# ---------------------------------------------------------------------------
import pickle as _pickle

_CALIB_SNAPSHOT_INTERVAL = 100


def _calib_fingerprint(model_out: Path) -> str:
    """以 resume.pt 的内容指纹标识训练状态; 训练状态变化后旧校准缓存自动失效。"""
    resume_path = model_out.with_name(
        f"{model_out.stem}.{TRAINING_ALGORITHM_VERSION}.resume.pt"
    )
    if resume_path.is_file():
        return _sha256(resume_path)
    return "no_resume_checkpoint"


def _calib_cache_dir(model_out: Path) -> Path:
    return model_out.parent / "_calib_cache"


def _load_calib_pickle(path, fingerprint: str):
    if path is None or not Path(path).is_file():
        return None
    try:
        with Path(path).open("rb") as stream:
            data = _pickle.load(stream)
    except Exception:
        return None
    if not isinstance(data, dict) or data.get("fingerprint") != fingerprint:
        return None
    return data


def _save_calib_pickle(path, payload: dict) -> None:
    """写校准缓存(失败不阻塞主流程)。"""
    try:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("wb") as stream:
            _pickle.dump(payload, stream, protocol=4)
        os.replace(tmp, path)
    except Exception:
        pass


def calibrate_postprocessing(
    model,
    split: SplitIndex,
    gt: ForegroundGTIndex,
    device,
    prototypes: PrototypeState | None,
    memory: PrototypeState | None,
    model_config: ModelConfig,
    decision: DecisionConfig,
    initial: PostProcessConfig,
    amp_dtype,
    channels_last: bool,
    progress_interval_sec: float = 5.0,
    cache_dir: Path | None = None,
    fingerprint: str = "",
) -> tuple[PostProcessConfig, dict]:
    """Calibrate tiny filtering plus robust confidence-to-ROI mapping on Val."""
    require_cv2()
    initial.validate()
    images = split.images[:initial.calibration_max_images] if initial.calibration_max_images else split.images
    if not images:
        raise RuntimeError("postprocess calibration split 为空")
    component_areas: list[int] = []
    component_fg_overlap: list[int] = []
    gt_areas: list[int] = []
    gt_widths: list[int] = []
    gt_heights: list[int] = []
    image_records: list[dict] = []
    foreground_total = 0
    raw_foreground_removed = 0
    background_total = 0
    raw_background_removed = 0
    # ---- 断点续跑: CCA 扫描 ----
    cca_snapshot_path = (
        cache_dir / "calib_cca.pkl" if cache_dir is not None else None
    )
    cca_snapshot = _load_calib_pickle(cca_snapshot_path, fingerprint)
    resume_from = 0
    if cca_snapshot is not None:
        component_areas = cca_snapshot["component_areas"]
        component_fg_overlap = cca_snapshot["component_fg_overlap"]
        gt_areas = cca_snapshot["gt_areas"]
        gt_widths = cca_snapshot["gt_widths"]
        gt_heights = cca_snapshot["gt_heights"]
        image_records = cca_snapshot["image_records"]
        foreground_total = cca_snapshot["foreground_total"]
        raw_foreground_removed = cca_snapshot["raw_foreground_removed"]
        background_total = cca_snapshot["background_total"]
        raw_background_removed = cca_snapshot["raw_background_removed"]
        resume_from = int(cca_snapshot.get("next_image_index", 0))
        if bool(cca_snapshot.get("done")):
            resume_from = len(images)
        if resume_from:
            print(
                f"[校准续跑] CCA 扫描从第 {min(resume_from + 1, len(images))}/"
                f"{len(images)} 张继续"
                f"({'已完成' if resume_from >= len(images) else '断点'})...",
                flush=True,
            )
    started = time.perf_counter()
    last_progress = started
    for image_index, path in enumerate(images, start=1):
        if image_index <= resume_from:
            continue
        bgr = imread_unicode(path)
        foreground = gt.mask(path.name, *bgr.shape[:2])
        maps, _ = infer_image(
            model, bgr, device, prototypes, memory, model_config,
            decision, amp_dtype, channels_last,
        )
        safe = np.asarray(maps["safe_background"], dtype=bool)
        raw_candidate = ~safe
        background = ~foreground
        foreground_total += int(foreground.sum())
        raw_foreground_removed += int((safe & foreground).sum())
        background_total += int(background.sum())
        raw_background_removed += int((safe & background).sum())
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            raw_candidate.astype(np.uint8), connectivity=initial.connectivity,
            ltype=cv2.CV_32S,
        )
        fg_overlap_by_label = np.bincount(
            labels[foreground].reshape(-1), minlength=count
        ) if foreground.any() else np.zeros(count, dtype=np.int64)
        for label in range(1, count):
            area = int(stats[label, cv2.CC_STAT_AREA])
            component_areas.append(area)
            component_fg_overlap.append(int(fg_overlap_by_label[label]))
        gt_count, _, gt_stats, _ = cv2.connectedComponentsWithStats(
            foreground.astype(np.uint8), connectivity=8, ltype=cv2.CV_32S
        )
        for label in range(1, gt_count):
            gt_areas.append(int(gt_stats[label, cv2.CC_STAT_AREA]))
            gt_widths.append(int(gt_stats[label, cv2.CC_STAT_WIDTH]))
            gt_heights.append(int(gt_stats[label, cv2.CC_STAT_HEIGHT]))
        fg_pixels = int(foreground.sum())
        fg_removed = int((safe & foreground).sum())
        image_records.append({
            "path": path,
            "foreground_pixels": fg_pixels,
            "raw_fg_error": fg_removed / max(1, fg_pixels),
            "gt_component_count": int(max(0, gt_count - 1)),
            "raw_component_count": int(max(0, count - 1)),
            "candidate_ratio": float(raw_candidate.mean()),
        })
        last_progress = print_live_progress(
            "Val后处理校准-CCA",
            image_index,
            len(images),
            started,
            last_progress,
            interval_sec=progress_interval_sec,
            extra=f"components={max(0, count - 1)} | candidate={100.0 * raw_candidate.mean():.2f}%",
        )
        if (
            cca_snapshot_path is not None
            and (
                image_index % _CALIB_SNAPSHOT_INTERVAL == 0
                or image_index == len(images)
            )
        ):
            _save_calib_pickle(cca_snapshot_path, {
                "fingerprint": fingerprint,
                "done": image_index >= len(images),
                "next_image_index": image_index,
                "component_areas": component_areas,
                "component_fg_overlap": component_fg_overlap,
                "gt_areas": gt_areas,
                "gt_widths": gt_widths,
                "gt_heights": gt_heights,
                "image_records": image_records,
                "foreground_total": foreground_total,
                "raw_foreground_removed": raw_foreground_removed,
                "background_total": background_total,
                "raw_background_removed": raw_background_removed,
            })
    area_array = np.asarray(component_areas, dtype=np.int64)
    overlap_array = np.asarray(component_fg_overlap, dtype=np.int64)
    gt_stats_report = {
        "area": _numeric_distribution(gt_areas),
        "bbox_width": _numeric_distribution(gt_widths),
        "bbox_height": _numeric_distribution(gt_heights),
    }
    gt_p01_value = gt_stats_report.get("area", {}).get("p01")
    gt_p01 = int(max(1, round(1 if gt_p01_value is None else gt_p01_value)))
    max_area_candidate = min(2048, max(128, gt_p01))
    area_candidates = sorted({
        value for value in (
            1, 2, 3, 4, 5, 8, 12, 16, 24, 32, 48, 64,
            96, 128, 192, 256, 384, 512, 768, 1024, gt_p01
        )
        if 1 <= value <= max_area_candidate
    })
    if initial.min_candidate_area > 0:
        area_candidates = sorted(set(area_candidates + [int(initial.min_candidate_area)]))
    area_sweep = []
    for threshold in area_candidates:
        tiny = area_array < int(threshold)
        extra_fg = int(overlap_array[tiny].sum()) if tiny.size else 0
        area_sweep.append({
            "min_candidate_area": int(threshold),
            "extra_foreground_pixels_removed": extra_fg,
            "extra_foreground_error": extra_fg / max(1, foreground_total),
            "components_removed": int(tiny.sum()) if tiny.size else 0,
            "component_pixels_removed": int(area_array[tiny].sum()) if tiny.size else 0,
        })
    raw_fg_error = raw_foreground_removed / max(1, foreground_total)
    # Tiny filtering may consume only the part of the global 1.2% foreground
    # budget that the raw fixed-threshold model has not already consumed.
    remaining_fg_budget = max(
        0.0, (1.0 - decision.min_foreground_recall) - raw_fg_error
    )
    tiny_filter_budget = min(
        float(initial.max_extra_foreground_error), remaining_fg_budget
    )
    if initial.min_candidate_area > 0:
        chosen_area = int(initial.min_candidate_area)
        chosen_area_row = next(row for row in area_sweep if row["min_candidate_area"] == chosen_area)
        if chosen_area_row["extra_foreground_error"] > tiny_filter_budget + 1.0e-15:
            raise ValueError(
                "手动 min_candidate_area 在 Val 上超出 foreground safety budget: "
                f"{chosen_area_row['extra_foreground_error']:.6g} > "
                f"{tiny_filter_budget:.6g}"
            )
    else:
        feasible_area = [
            row for row in area_sweep
            if row["extra_foreground_error"] <= tiny_filter_budget + 1.0e-15
        ]
        if feasible_area:
            chosen_area_row = max(
                feasible_area,
                key=lambda row: (
                    row["components_removed"],
                    row["component_pixels_removed"],
                    -row["min_candidate_area"],
                ),
            )
        else:
            chosen_area_row = min(
                area_sweep,
                key=lambda row: (
                    row["extra_foreground_error"],
                    -row["components_removed"],
                    row["min_candidate_area"],
                ),
            )
        chosen_area = int(chosen_area_row["min_candidate_area"])

    statistic_candidates = (
        [initial.confidence_statistic]
        if initial.confidence_statistic != "auto"
        else ["trimmed_mean", "median", "mean", "upper_quartile"]
    )
    threshold_candidates = (
        [float(initial.confidence_expansion_threshold)]
        if initial.confidence_expansion_threshold >= 0.0
        else [0.55, 0.65, 0.75, 0.85]
    )
    beta_candidates = (
        [float(initial.confidence_expansion_beta)]
        if initial.confidence_expansion_beta > 0.0
        else [2.0, 4.0, 6.0]
    )
    mapping_configs = [
        PostProcessConfig(
            connectivity=initial.connectivity,
            min_candidate_area=chosen_area,
            confidence_statistic=statistic,
            confidence_expansion_threshold=c0,
            confidence_expansion_beta=beta,
            confidence_trim_fraction=initial.confidence_trim_fraction,
            max_area_scale=MAX_ROI_AREA_SCALE,
            max_extra_foreground_error=initial.max_extra_foreground_error,
            calibration_max_images=initial.calibration_max_images,
            visualization_dir=initial.visualization_dir,
        )
        for statistic in statistic_candidates
        for c0 in threshold_candidates
        for beta in beta_candidates
    ]
    mapping_acc = {
        (config.confidence_statistic,
         config.confidence_expansion_threshold,
         config.confidence_expansion_beta): {
            "foreground_removed": 0,
            "background_removed": 0,
            "final_pixels": 0,
            "filtered_pixels": 0,
            "base_union_pixels": 0,
            "base_roi_area_sum": 0,
            "final_roi_area_sum": 0,
            "roi_count": 0,
            "max_roi_count": 0,
            "raw_component_count": 0,
            "tiny_component_removed_count": 0,
            "foreground_context_gain_pixels": 0,
            "area_expansion_ratios": [],
            "latency_ms": [],
        }
        for config in mapping_configs
    }
    second_started = time.perf_counter()
    last_progress = second_started
    # ---- 断点续跑: ConfidenceROI 扫描 ----
    conf_snapshot_path = (
        cache_dir / "calib_conf.pkl" if cache_dir is not None else None
    )
    conf_snapshot = _load_calib_pickle(conf_snapshot_path, fingerprint)
    resume_from_conf = 0
    if conf_snapshot is not None:
        if int(conf_snapshot.get("chosen_area", -1)) == int(chosen_area):
            mapping_acc = conf_snapshot["mapping_acc"]
            resume_from_conf = int(conf_snapshot.get("next_image_index", 0))
            if bool(conf_snapshot.get("done")):
                resume_from_conf = len(images)
            if resume_from_conf:
                print(
                    f"[校准续跑] ConfidenceROI 扫描从第 "
                    f"{min(resume_from_conf + 1, len(images))}/{len(images)} 张继续"
                    f"({'已完成' if resume_from_conf >= len(images) else '断点'})...",
                    flush=True,
                )
        else:
            print(
                "[校准续跑] 已缓存的 ConfidenceROI 扫描与当前 min_area 不一致, "
                "重新扫描...",
                flush=True,
            )
    for image_index, path in enumerate(images, start=1):
        if image_index <= resume_from_conf:
            continue
        bgr = imread_unicode(path)
        foreground = gt.mask(path.name, *bgr.shape[:2])
        background = ~foreground
        maps, _ = infer_image(
            model, bgr, device, prototypes, memory, model_config,
            decision, amp_dtype, channels_last,
        )
        raw_candidate = ~np.asarray(maps["safe_background"], dtype=bool)
        non_background_confidence = np.asarray(
            maps["foreground_probability"], dtype=np.float32
        )
        for candidate_config in mapping_configs:
            post = postprocess_candidate_mask(
                raw_candidate, non_background_confidence, candidate_config
            )
            final_candidate = np.asarray(post["final_candidate_mask"], dtype=bool)
            base_candidate = np.asarray(post["base_candidate_mask"], dtype=bool)
            post_safe = ~final_candidate
            key = (
                candidate_config.confidence_statistic,
                candidate_config.confidence_expansion_threshold,
                candidate_config.confidence_expansion_beta,
            )
            acc = mapping_acc[key]
            acc["foreground_removed"] += int((post_safe & foreground).sum())
            acc["background_removed"] += int((post_safe & background).sum())
            acc["final_pixels"] += int(final_candidate.sum())
            acc["filtered_pixels"] += int(post["filtered_candidate_pixels"])
            acc["base_union_pixels"] += int(base_candidate.sum())
            acc["base_roi_area_sum"] += int(sum(
                roi["base_area"] for roi in post["rois"]
            ))
            acc["final_roi_area_sum"] += int(sum(
                roi["final_area"] for roi in post["rois"]
            ))
            acc["roi_count"] += int(post["final_roi_count"])
            acc["max_roi_count"] = max(acc["max_roi_count"], int(post["final_roi_count"]))
            acc["raw_component_count"] += int(post["raw_component_count"])
            acc["tiny_component_removed_count"] += int(
                post["tiny_component_removed_count"]
            )
            acc["foreground_context_gain_pixels"] += max(
                0,
                int((final_candidate & foreground).sum())
                - int((base_candidate & foreground).sum()),
            )
            acc["area_expansion_ratios"].extend(
                float(roi["area_scale"]) for roi in post["rois"]
            )
            acc["latency_ms"].append(1000.0 * float(post["latency_sec"]))
        last_progress = print_live_progress(
            "Val后处理校准-ConfidenceROI",
            image_index,
            len(images),
            second_started,
            last_progress,
            interval_sec=progress_interval_sec,
            extra=f"min_area={chosen_area}",
        )
        if (
            conf_snapshot_path is not None
            and (
                image_index % _CALIB_SNAPSHOT_INTERVAL == 0
                or image_index == len(images)
            )
        ):
            _save_calib_pickle(conf_snapshot_path, {
                "fingerprint": fingerprint,
                "done": image_index >= len(images),
                "next_image_index": image_index,
                "chosen_area": int(chosen_area),
                "mapping_acc": mapping_acc,
            })
    confidence_mapping_sweep = []
    # foreground_total + background_total is the exact pixel total.
    total_pixels = foreground_total + background_total
    for key, acc in mapping_acc.items():
        statistic, c0, beta = key
        fg_error = acc["foreground_removed"] / max(1, foreground_total)
        filtered_pixels = int(acc["filtered_pixels"])
        final_pixels = int(acc["final_pixels"])
        ratios = list(acc["area_expansion_ratios"])
        confidence_mapping_sweep.append({
            "confidence_statistic": statistic,
            "confidence_expansion_threshold": float(c0),
            "confidence_expansion_beta": float(beta),
            "post_foreground_to_background_error": fg_error,
            "post_fg_preservation_recall": 1.0 - fg_error,
            "post_background_removal_rate": acc["background_removed"] / max(1, background_total),
            "candidate_area_ratio": final_pixels / max(1, total_pixels),
            "raw_component_count": int(acc["raw_component_count"]),
            "tiny_component_removed_count": int(acc["tiny_component_removed_count"]),
            "final_roi_count": int(acc["roi_count"]),
            "candidate_roi_count_per_image": acc["roi_count"] / max(1, len(images)),
            "max_roi_count": int(acc["max_roi_count"]),
            "average_base_roi_area": acc["base_roi_area_sum"] / max(1, acc["roi_count"]),
            "average_final_roi_area": acc["final_roi_area_sum"] / max(1, acc["roi_count"]),
            "mean_area_expansion_ratio": statistics.mean(ratios) if ratios else 1.0,
            "max_area_expansion_ratio": max(ratios, default=1.0),
            "foreground_context_gain_pixels": int(acc["foreground_context_gain_pixels"]),
            "component_fill_ratio": filtered_pixels / max(1, acc["base_roi_area_sum"]),
            "template_friendly_geometry": "all_axis_aligned_rectangles",
            "postprocess_latency_mean_ms": statistics.mean(acc["latency_ms"]) if acc["latency_ms"] else 0.0,
        })
    feasible_mappings = [
        row for row in confidence_mapping_sweep
        if row["post_fg_preservation_recall"] + 1.0e-15
        >= decision.min_foreground_recall
        and row["post_foreground_to_background_error"]
        <= raw_fg_error + initial.max_extra_foreground_error + 1.0e-15
    ]
    if not feasible_mappings:
        raise RuntimeError(
            "No confidence-adaptive ROI configuration satisfies "
            f"foreground_preservation_recall >= {decision.min_foreground_recall:.3f}"
        )
    statistic_tie_preference = {
        "trimmed_mean": 3, "median": 2, "mean": 1, "upper_quartile": 0
    }
    chosen_mapping_row = max(
        feasible_mappings,
        key=lambda row: (
            row["post_background_removal_rate"],
            row["foreground_context_gain_pixels"],
            -row["candidate_area_ratio"],
            statistic_tie_preference[row["confidence_statistic"]],
            row["confidence_expansion_threshold"],
            row["confidence_expansion_beta"],
        ),
    )
    finalized = PostProcessConfig(
        connectivity=initial.connectivity,
        min_candidate_area=chosen_area,
        confidence_statistic=str(chosen_mapping_row["confidence_statistic"]),
        confidence_expansion_threshold=float(
            chosen_mapping_row["confidence_expansion_threshold"]
        ),
        confidence_expansion_beta=float(
            chosen_mapping_row["confidence_expansion_beta"]
        ),
        confidence_trim_fraction=initial.confidence_trim_fraction,
        max_area_scale=MAX_ROI_AREA_SCALE,
        max_extra_foreground_error=initial.max_extra_foreground_error,
        calibration_max_images=initial.calibration_max_images,
        visualization_dir=initial.visualization_dir,
    )
    finalized.validate()

    def choose_record(predicate, key, reverse=False):
        candidates = [record for record in image_records if predicate(record)]
        if not candidates:
            candidates = image_records
        return sorted(candidates, key=key, reverse=reverse)[0]

    samples = {
        "simple_background": choose_record(
            lambda record: record["foreground_pixels"] == 0,
            key=lambda record: record["candidate_ratio"],
        )["path"],
        "complex_background": choose_record(
            lambda record: True,
            key=lambda record: record["candidate_ratio"], reverse=True,
        )["path"],
        "small_target": choose_record(
            lambda record: record["foreground_pixels"] > 0,
            key=lambda record: record["foreground_pixels"],
        )["path"],
        "multi_target": choose_record(
            lambda record: record["gt_component_count"] >= 2,
            key=lambda record: record["gt_component_count"], reverse=True,
        )["path"],
        "hard_foreground": choose_record(
            lambda record: record["foreground_pixels"] > 0,
            key=lambda record: record["raw_fg_error"], reverse=True,
        )["path"],
        "fragmented": choose_record(
            lambda record: True,
            key=lambda record: record["raw_component_count"], reverse=True,
        )["path"],
    }
    visualizations = save_postprocess_visualizations(
        samples,
        Path(finalized.visualization_dir),
        model,
        gt,
        device,
        prototypes,
        memory,
        model_config,
        decision,
        finalized,
        amp_dtype,
        channels_last,
    )
    report = {
        "split": split.name,
        "images": len(images),
        "gt_object_statistics": gt_stats_report,
        "raw_metrics": {
            "foreground_to_background_error": raw_fg_error,
            "foreground_preservation_recall": 1.0 - raw_fg_error,
            "background_removal_rate": raw_background_removed / max(1, background_total),
        },
        "area_sweep": area_sweep,
        "selected_area": chosen_area_row,
        "confidence_mapping_sweep": confidence_mapping_sweep,
        "selected_confidence_mapping": chosen_mapping_row,
        "selection_rule": (
            f"Val only; require post FG recall>={100.0 * MIN_FOREGROUND_RECALL:.1f}% and tiny-filter safety; "
            "then maximize post background removal, with context/area/robustness tie-breaks"
        ),
        "selected_config": asdict(finalized),
        "visualizations": visualizations,
    }
    report_path = Path(finalized.visualization_dir).parent / "postprocess_calibration.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )
    report["report_path"] = str(report_path.resolve())
    return finalized, report


def _checkpoint_rank(metrics: dict, decision: DecisionConfig) -> tuple:
    """Rank the fixed 0.76 operating point only; no Pareto/near-zero bonus."""
    return _candidate_rank(metrics, decision)


def select_best_checkpoint_record(
    records: Sequence[dict],
    decision: DecisionConfig,
) -> dict:
    """Return a formal feasible best and a separately named fallback record."""
    decision.validate()

    def metrics_of(record: dict) -> dict:
        return record.get("val", record)

    feasible = [
        record for record in records
        if float(metrics_of(record)["foreground_preservation_recall"])
        >= decision.min_foreground_recall
    ]
    best = max(
        feasible,
        key=lambda record: (
            float(metrics_of(record)["background_removal_rate"]),
            float(metrics_of(record).get("hard_foreground_recall", 0.0)),
            -float(metrics_of(record).get("loss", float("inf"))),
            float(metrics_of(record)["foreground_preservation_recall"]),
            -float(metrics_of(record).get("retrieval_ratio", 1.0)),
        ),
        default=None,
    )
    fallback = max(
        records,
        key=lambda record: (
            float(metrics_of(record)["foreground_preservation_recall"]),
            float(metrics_of(record)["background_removal_rate"]),
        ),
        default=None,
    )
    return {
        "best": best,
        "fallback": fallback,
        "feasible_count": len(feasible),
        "selection_rule": (
            f"foreground_preservation_recall>={MIN_FOREGROUND_RECALL:.3f}; then maximize "
            "background_removal_rate"
        ),
    }


def write_training_metrics_csv(path: Path, history: Sequence[dict]) -> None:
    """Write exactly one compact row per fully validated epoch."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(TRAINING_METRICS_FIELDS))
        writer.writeheader()
        seen_epochs: set[int] = set()
        for record in history:
            if "epoch" not in record or not isinstance(record.get("val"), dict):
                continue
            epoch = int(record["epoch"])
            if epoch in seen_epochs:
                raise ValueError(f"training history 中 epoch={epoch} 重复")
            seen_epochs.add(epoch)
            val = record["val"]
            writer.writerow({
                "epoch": epoch,
                "train_loss": f"{float(record['loss']):.9f}",
                "val_loss": f"{float(val['loss']):.9f}",
                "foreground_preservation_recall": (
                    f"{float(val['foreground_preservation_recall']):.9f}"
                ),
                "background_removal_rate": (
                    f"{float(val['background_removal_rate']):.9f}"
                ),
                "hard_foreground_recall": (
                    f"{float(val['hard_foreground_recall']):.9f}"
                ),
            })
    os.replace(temporary, path)


def exact_evaluate(
    model,
    split: SplitIndex,
    gt: ForegroundGTIndex,
    device,
    prototypes: PrototypeState | None,
    memory: PrototypeState | None,
    model_config: ModelConfig,
    decision: DecisionConfig,
    amp_dtype,
    channels_last: bool,
    max_images: int = 0,
    progress_label: str | None = None,
    progress_interval_sec: float = 5.0,
    loss_patch_size: int = 384,
    loss_train_config: TrainConfig | None = None,
    postprocess_config: PostProcessConfig | None = None,
    background_prior_config: BackgroundPriorConfig | None = None,
    compute_loss: bool = True,
) -> dict:
    prior = background_prior_config or BackgroundPriorConfig()
    prior.validate()
    foreground_total = foreground_removed = 0
    background_total = background_removed = 0
    hard_total = hard_removed = 0
    retrieval_images = 0
    latencies: list[float] = []
    loss_sums: dict[str, float] = defaultdict(float)
    post_acc = {
        "foreground_removed": 0,
        "background_removed": 0,
        "candidate_component_count": 0,
        "tiny_component_removed_count": 0,
        "final_roi_count": 0,
        "max_roi_count": 0,
        "base_roi_area_sum": 0,
        "final_roi_area_sum": 0,
        "area_expansion_ratios": [],
        "raw_candidate_pixels": 0,
        "filtered_candidate_pixels": 0,
        "final_candidate_pixels": 0,
        "total_pixels": 0,
        "latency_ms": [],
    }
    image_prior_records: list[dict] = []
    images = split.images[:max_images] if max_images else split.images
    progress_started = time.perf_counter()
    last_progress = progress_started
    model.eval()
    for image_index, path in enumerate(images, start=1):
        bgr = imread_unicode(path)
        foreground = gt.mask(path.name, *bgr.shape[:2])
        maps, latency = infer_image(
            model, bgr, device, prototypes, memory, model_config,
            decision, amp_dtype, channels_last,
            foreground_gt=foreground if compute_loss else None,
            data_config=gt.config if compute_loss else None,
            loss_patch_size=loss_patch_size,
            loss_train_config=loss_train_config,
        )
        for name, value in maps.items():
            if name == "loss" or name.startswith("loss_"):
                loss_sums[name] += float(value)
        safe = np.asarray(maps["safe_background"], dtype=bool)
        background = ~foreground
        foreground_total += int(foreground.sum())
        foreground_removed += int((safe & foreground).sum())
        background_total += int(background.sum())
        background_removed += int((safe & background).sum())
        retrieval_images += int(maps["retrieval_used"])
        latencies.append(latency)
        hard = np.zeros_like(foreground, dtype=bool)
        if foreground.any():
            similarity = np.asarray(maps["prototype_similarity"])
            hard_threshold = np.quantile(
                similarity[foreground], decision.hard_foreground_quantile
            )
            hard = foreground & (similarity >= hard_threshold)
            hard_total += int(hard.sum())
            hard_removed += int((safe & hard).sum())
        if prior.enabled:
            total_px = int(safe.size)
            fg_px = int(foreground.sum())
            bg_px = int(background.sum())
            fg_removed_image = int((safe & foreground).sum())
            bg_removed_image = int((safe & background).sum())
            safe_ratio = float(safe.mean())
            fg_probability_map = np.asarray(maps["foreground_probability"], dtype=np.float32)
            bg_confidence_map = np.asarray(maps["background_confidence"], dtype=np.float32)
            proto_similarity_map = np.asarray(maps["prototype_similarity"], dtype=np.float32)
            image_prior_records.append({
                "image": path.name,
                "foreground_pixels": fg_px,
                "foreground_removed": fg_removed_image,
                "background_pixels": bg_px,
                "background_removed": bg_removed_image,
                "foreground_area_ratio": fg_px / max(1, total_px),
                "gt_background_ratio": bg_px / max(1, total_px),
                "safe_background_ratio": safe_ratio,
                "foreground_probability_mean": float(fg_probability_map.mean()),
                "foreground_probability_p90": float(np.quantile(fg_probability_map, 0.90)),
                "background_confidence_mean": float(bg_confidence_map.mean()),
                "background_confidence_p10": float(np.quantile(bg_confidence_map, 0.10)),
                "prototype_similarity_mean": float(proto_similarity_map.mean()),
            })
        if postprocess_config is not None:
            post = postprocess_candidate_mask(
                ~safe,
                np.asarray(maps["foreground_probability"], dtype=np.float32),
                postprocess_config,
            )
            final_candidate = np.asarray(post["final_candidate_mask"], dtype=bool)
            post_safe = ~final_candidate
            post_acc["foreground_removed"] += int((post_safe & foreground).sum())
            post_acc["background_removed"] += int((post_safe & background).sum())
            post_acc["candidate_component_count"] += int(post["raw_component_count"])
            post_acc["tiny_component_removed_count"] += int(post["tiny_component_removed_count"])
            post_acc["final_roi_count"] += int(post["final_roi_count"])
            post_acc["max_roi_count"] = max(
                int(post_acc["max_roi_count"]), int(post["final_roi_count"])
            )
            post_acc["base_roi_area_sum"] += int(sum(
                roi["base_area"] for roi in post["rois"]
            ))
            post_acc["final_roi_area_sum"] += int(sum(
                roi["final_area"] for roi in post["rois"]
            ))
            post_acc["area_expansion_ratios"].extend(
                float(roi["area_scale"]) for roi in post["rois"]
            )
            post_acc["raw_candidate_pixels"] += int(post["raw_candidate_pixels"])
            post_acc["filtered_candidate_pixels"] += int(post["filtered_candidate_pixels"])
            post_acc["final_candidate_pixels"] += int(final_candidate.sum())
            post_acc["total_pixels"] += int(final_candidate.size)
            post_acc["latency_ms"].append(1000.0 * float(post["latency_sec"]))
        if progress_label:
            current_error = foreground_removed / max(1, foreground_total)
            current_removal = background_removed / max(1, background_total)
            last_progress = print_live_progress(
                progress_label,
                image_index,
                len(images),
                progress_started,
                last_progress,
                interval_sec=progress_interval_sec,
                extra=(
                    f"FG保留={100.0 * (1.0 - current_error):.3f}% | "
                    f"BG去除={100.0 * current_removal:.2f}% | "
                    f"safe占比={100.0 * float(safe.mean()):.2f}% | "
                    f"loss={loss_sums['loss'] / image_index:.5f} | "
                    f"latency={1000.0 * latency:.2f}ms | "
                    f"retrieval={'yes' if maps['retrieval_used'] else 'no'}"
                ),
            )
    if not images:
        raise RuntimeError(f"{split.name} split 为空")
    foreground_error = foreground_removed / max(1, foreground_total)
    latency_ms = [value * 1000.0 for value in latencies]
    mean_losses = {
        name: value / len(images) for name, value in loss_sums.items()
    }
    result = {
        "split": split.name,
        "images": len(images),
        "loss": mean_losses.get("loss", float("nan")),
        "loss_components": {
            name[5:]: value
            for name, value in mean_losses.items()
            if name.startswith("loss_")
        },
        "foreground_pixels": foreground_total,
        "foreground_preservation_recall": 1.0 - foreground_error,
        "foreground_to_background_error": foreground_error,
        "background_pixels": background_total,
        "background_removal_rate": background_removed / max(1, background_total),
        "hard_foreground_recall": 1.0 - hard_removed / max(1, hard_total),
        "retrieval_ratio": retrieval_images / len(images),
        "latency_mean_ms_including_transfer": statistics.mean(latency_ms),
        "latency_median_ms_including_transfer": statistics.median(latency_ms),
        "latency_p95_ms_including_transfer": float(np.percentile(latency_ms, 95)),
        "throughput_images_per_sec_serial": 1000.0 / max(statistics.mean(latency_ms), 1e-9),
    }
    if prior.enabled:
        safe_ratios = [float(row["safe_background_ratio"]) for row in image_prior_records]
        fg_ratios = [float(row["foreground_area_ratio"]) for row in image_prior_records]
        gt_bg_ratios = [float(row["gt_background_ratio"]) for row in image_prior_records]
        near_zero = [
            row for row in image_prior_records
            if float(row["safe_background_ratio"]) <= prior.near_zero_safe_background_ratio
        ]
        reason_counts: Counter[str] = Counter()
        for row in near_zero:
            fg_over = float(row["foreground_probability_mean"]) >= decision.foreground_veto_threshold
            bg_low = float(row["background_confidence_mean"]) < BACKGROUND_THRESHOLD
            if fg_over and bg_low:
                reason = "foreground_overactivation_and_background_evidence_low"
            elif fg_over:
                reason = "foreground_head_overactivation"
            elif bg_low:
                reason = "background_or_prototype_evidence_low"
            else:
                reason = "uncertainty_margin_or_spatially_mixed_gate"
            row["diagnostic_reason"] = reason
            reason_counts[reason] += 1

        positive = [row for row in image_prior_records if int(row["foreground_pixels"]) > 0]
        if positive:
            positive_ratios = np.asarray(
                [float(row["foreground_area_ratio"]) for row in positive], dtype=np.float64
            )
            small_threshold = float(np.quantile(positive_ratios, prior.small_target_quantile))
            small_subset = [
                row for row in positive
                if float(row["foreground_area_ratio"]) <= small_threshold + 1e-15
            ]
        else:
            small_threshold = None
            small_subset = []
        no_target_subset = [row for row in image_prior_records if int(row["foreground_pixels"]) == 0]
        result["background_occupancy_prior"] = {
            "role": "diagnostic_and_model_selection_only_never_forced_deletion",
            "safe_background_ratio_distribution": _ratio_distribution(safe_ratios),
            "gt_background_ratio_distribution": _ratio_distribution(gt_bg_ratios),
            "foreground_area_ratio_distribution": _ratio_distribution(fg_ratios),
            "near_zero_safe_background_ratio_cutoff": float(prior.near_zero_safe_background_ratio),
            "near_zero_safe_background_image_count": len(near_zero),
            "near_zero_safe_background_image_rate": len(near_zero) / max(1, len(image_prior_records)),
            "near_zero_diagnostic_reason_counts": dict(reason_counts),
            "per_image_safe_background_ratio": [
                {
                    "image": row["image"],
                    "safe_background_ratio": float(row["safe_background_ratio"]),
                    "foreground_area_ratio": float(row["foreground_area_ratio"]),
                    "gt_background_ratio": float(row["gt_background_ratio"]),
                }
                for row in image_prior_records
            ],
            "near_zero_failure_examples": sorted(
                near_zero, key=lambda row: float(row["safe_background_ratio"])
            )[: prior.max_failure_examples],
            "small_target_positive_subset": {
                "selection": "positive GT images with foreground_area_ratio <= split positive-image quantile",
                "quantile": float(prior.small_target_quantile),
                "foreground_area_ratio_threshold": small_threshold,
                **_subset_metrics_from_image_records(small_subset),
            },
            "no_target_dominant_background_subset": _subset_metrics_from_image_records(
                no_target_subset
            ),
        }
        if progress_label and near_zero:
            small_metrics = result["background_occupancy_prior"]["small_target_positive_subset"]
            print(
                f"[BackgroundPrior][WARN] {split.name}: near-zero safe-background "
                f"{len(near_zero)}/{len(image_prior_records)} "
                f"(阈值<={100.0 * prior.near_zero_safe_background_ratio:.2f}%) | "
                f"原因={dict(reason_counts)} | "
                f"small-target BG去除={small_metrics.get('background_removal_rate')}",
                flush=True,
            )
    if postprocess_config is not None:
        post_fg_error = post_acc["foreground_removed"] / max(1, foreground_total)
        post_latency = list(post_acc["latency_ms"])
        filtered_pixels = int(post_acc["filtered_candidate_pixels"])
        final_pixels = int(post_acc["final_candidate_pixels"])
        total_pixels = int(post_acc["total_pixels"])
        roi_count = int(post_acc["final_roi_count"])
        expansion_ratios = list(post_acc["area_expansion_ratios"])
        result["postprocess_metrics"] = {
            "post_fg_preservation_recall": 1.0 - post_fg_error,
            "post_foreground_to_background_error": post_fg_error,
            "post_background_removal_rate": post_acc["background_removed"] / max(1, background_total),
            "candidate_component_count": int(post_acc["candidate_component_count"]),
            "candidate_components_per_image": post_acc["candidate_component_count"] / max(1, len(images)),
            "tiny_component_removed_count": int(post_acc["tiny_component_removed_count"]),
            "tiny_components_removed_per_image": post_acc["tiny_component_removed_count"] / max(1, len(images)),
            "final_roi_count": roi_count,
            "candidate_roi_count_per_image": roi_count / max(1, len(images)),
            "max_roi_count": int(post_acc["max_roi_count"]),
            "average_base_roi_area": post_acc["base_roi_area_sum"] / max(1, roi_count),
            "average_final_roi_area": post_acc["final_roi_area_sum"] / max(1, roi_count),
            "mean_area_expansion_ratio": (
                statistics.mean(expansion_ratios) if expansion_ratios else 1.0
            ),
            "max_area_expansion_ratio": max(expansion_ratios, default=1.0),
            "raw_candidate_area_ratio": post_acc["raw_candidate_pixels"] / max(1, total_pixels),
            "filtered_candidate_area_ratio": filtered_pixels / max(1, total_pixels),
            "candidate_area_ratio": final_pixels / max(1, total_pixels),
            "rectangle_coverage": filtered_pixels / max(1, final_pixels),
            "rectangle_union_expansion_ratio": final_pixels / max(1, filtered_pixels),
            "postprocess_latency_mean_ms": statistics.mean(post_latency) if post_latency else 0.0,
            "postprocess_latency_p95_ms": float(np.percentile(post_latency, 95)) if post_latency else 0.0,
            "postprocess_config": asdict(postprocess_config),
        }
    return result


def save_deployment_checkpoint(
    path: Path,
    model,
    model_config: ModelConfig,
    data_config: DataConfig,
    decision: DecisionConfig,
    prototypes: PrototypeState | None,
    memory: PrototypeState | None,
    calibration: dict,
    training_summary: dict,
    postprocess_config: PostProcessConfig | None = None,
    background_prior_config: BackgroundPriorConfig | None = None,
) -> None:
    decision.validate()
    if not math.isclose(
        decision.background_threshold, BACKGROUND_THRESHOLD,
        rel_tol=0.0, abs_tol=1.0e-12,
    ):
        raise AssertionError(f"refusing to serialize a non-{BACKGROUND_THRESHOLD:.2f} background threshold")
    if postprocess_config is not None:
        postprocess_config.validate()
        if not postprocess_config.is_frozen():
            raise ValueError("refusing to serialize an uncalibrated postprocess config")
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "format": FORMAT_VERSION,
        "model_state": model.state_dict(),
        "model_config": asdict(model_config),
        "data_config": asdict(data_config),
        "decision_config": asdict(decision),
        "prototypes": None if prototypes is None else prototypes.cpu_dict(),
        "memory": None if memory is None else memory.cpu_dict(),
        "calibration": calibration,
        "training_summary": training_summary,
        "training_algorithm_version": TRAINING_ALGORITHM_VERSION,
        "postprocess_config": (
            None if postprocess_config is None else asdict(postprocess_config)
        ),
        "background_prior_config": (
            None if background_prior_config is None else asdict(background_prior_config)
        ),
        "safety_invariant": (
            "only high-confidence background below the foreground veto is removed"
        ),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    os.replace(temporary, path)
    metadata = {
        key: value for key, value in checkpoint.items()
        if key not in {"model_state", "prototypes", "memory"}
    }
    metadata_summary = dict(training_summary)
    guard = metadata_summary.get("leakage_guard")
    if guard is not None:
        metadata_summary["leakage_guard"] = _leakage_guard_json_summary(guard)
    metadata["training_summary"] = metadata_summary
    metadata.update({
        "model_parameters": model_size_parameters(model),
        "model_file_mb": path.stat().st_size / 1024 ** 2,
        "prototype_count": 0 if prototypes is None else int(prototypes.vectors.shape[0]),
        "memory_count": 0 if memory is None else int(memory.vectors.shape[0]),
        "memory_bytes": 0 if memory is None else sum(
            value.numel() * value.element_size()
            for value in (memory.vectors, memory.radii, memory.occupancy, memory.variance)
        ),
    })
    path.with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def save_resume_checkpoint(
    path: Path,
    model,
    optimizer,
    scheduler,
    scaler,
    epoch: int,
    best_score: tuple,
    prototypes: PrototypeState | None,
    training_history: list[dict],
    planned_total_epochs: int | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": FORMAT_VERSION + "_resume",
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict(),
        "epoch": int(epoch),
        "best_score": tuple(best_score),
        "prototypes": None if prototypes is None else prototypes.cpu_dict(),
        "training_history": training_history,
        "planned_total_epochs": (
            None if planned_total_epochs is None else int(planned_total_epochs)
        ),
        "training_algorithm_version": TRAINING_ALGORITHM_VERSION,
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_deployment_checkpoint(path: Path, device, channels_last: bool):
    if not path.is_file():
        raise FileNotFoundError(f"模型不存在: {path}")
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    if checkpoint.get("format") != FORMAT_VERSION:
        raise ValueError(f"不支持的 checkpoint format: {checkpoint.get('format')}")
    model_config = ModelConfig(**checkpoint["model_config"])
    data_config = DataConfig(**checkpoint["data_config"])
    decision_payload = dict(checkpoint["decision_config"])
    # Backward-compatible loading of v11 checkpoints for evaluation only.
    decision_payload.pop("target_foreground_error", None)
    # Old checkpoints may be inspected, but this program's deployment decision
    # is always re-locked to the v14 invariants during loading.
    decision_payload["background_threshold"] = BACKGROUND_THRESHOLD
    decision_payload["min_foreground_recall"] = MIN_FOREGROUND_RECALL
    decision = DecisionConfig(**decision_payload)
    model = SafeBackgroundNet(
        width=model_config.width, embedding_dim=model_config.embedding_dim
    ).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    if channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    model.eval()
    prototypes = (
        None if checkpoint.get("prototypes") is None
        else PrototypeState.from_dict(checkpoint["prototypes"]).to(device)
    )
    memory = (
        None if checkpoint.get("memory") is None
        else PrototypeState.from_dict(checkpoint["memory"]).to(device)
    )
    if prototypes is not None and prototypes.contamination_count != 0:
        raise ValueError("拒绝加载 foreground-contaminated prototypes")
    if memory is not None and memory.contamination_count != 0:
        raise ValueError("拒绝加载 foreground-contaminated memory")
    return model, model_config, data_config, decision, prototypes, memory, checkpoint


def train_pipeline(
    gt_json_paths,
    train_dir: Path,
    val_dir: Path,
    model_out: Path,
    data_config: DataConfig,
    model_config: ModelConfig,
    decision: DecisionConfig,
    train_config: TrainConfig,
    postprocess_config: PostProcessConfig,
    background_prior_config: BackgroundPriorConfig,
    device_name: str,
    deterministic: bool = False,
    training_metrics_csv_path: Path | None = None,
) -> dict:
    require_torch()
    require_cv2()
    seed_everything()
    data_config.validate()
    model_config.validate()
    decision.validate()
    postprocess_config.validate()
    if int(train_config.epochs) != DEFAULT_EPOCHS:
        raise ValueError(
            f"本构建固定训练 epoch={DEFAULT_EPOCHS}，实际配置={train_config.epochs}"
        )
    baseline_backup_path: Path | None = None
    if model_out.is_file():
        existing_version = None
        try:
            try:
                existing_checkpoint = torch.load(
                    model_out, map_location="cpu", weights_only=False
                )
            except TypeError:
                existing_checkpoint = torch.load(model_out, map_location="cpu")
            existing_version = existing_checkpoint.get("training_algorithm_version")
            del existing_checkpoint
        except Exception:
            existing_version = None
        if existing_version != TRAINING_ALGORITHM_VERSION:
            baseline_backup_path = model_out.with_name(
                f"{model_out.stem}.pre_{TRAINING_ALGORITHM_VERSION}{model_out.suffix}"
            )
            if not baseline_backup_path.exists():
                baseline_backup_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(model_out, baseline_backup_path)
                old_metadata = model_out.with_suffix(".json")
                if old_metadata.is_file():
                    shutil.copy2(old_metadata, baseline_backup_path.with_suffix(".json"))
            print(
                f"[Baseline] 旧 deployment checkpoint 已保留："
                f"{baseline_backup_path.resolve()}",
                flush=True,
            )
    print("[训练初始化 1/6] 读取 COCO GT JSON 并建立 ImageId 索引...", flush=True)
    gt = ForegroundGTIndex(gt_json_paths, data_config)
    print("[训练初始化 2/6] 扫描 train/val 图片...", flush=True)
    train_split = build_split_index("train", train_dir)
    val_split = build_split_index("val", val_dir)
    print(
        f"[训练初始化] train={len(train_split.images):,} 张，"
        f"val={len(val_split.images):,} 张",
        flush=True,
    )
    print("[训练初始化 3/6] 复核 train/val 文件名隔离...", flush=True)
    assert_disjoint_splits(
        [train_split, val_split], verify_content=False
    )
    verify_csv_coverage(gt, [train_split, val_split])
    train_val_records = [
        (split.name, path)
        for split in (train_split, val_split)
        for path in split.images
    ]
    train_val_paths = [path for _, path in train_val_records]
    image_id_guard = build_bloom_filter(
        path.name.casefold() for path in train_val_paths
    )
    content_guard = None
    if data_config.verify_content_leakage:
        print(
            f"[训练初始化 4/6] 构建 checkpoint 防泄漏指纹："
            f"共 {len(train_val_paths):,} 张...",
            flush=True,
        )
        hash_started = time.perf_counter()
        last_hash_progress = hash_started
        digests: list[str] = []
        digest_owner: dict[str, tuple[str, Path]] = {}
        for index, (split_name, path) in enumerate(train_val_records, start=1):
            digest = _sha256(path)
            previous = digest_owner.get(digest)
            if previous is not None and previous[0] != split_name:
                raise ValueError(
                    "数据泄漏: train/val 存在字节相同图片: "
                    f"{previous[1]} <-> {path}"
                )
            digest_owner.setdefault(digest, (split_name, path))
            digests.append(digest)
            last_hash_progress = print_live_progress(
                "文件指纹",
                index,
                len(train_val_paths),
                hash_started,
                last_hash_progress,
                interval_sec=train_config.progress_interval_sec,
                extra=f"当前={path.name}",
            )
        content_guard = build_bloom_filter(digests)
    else:
        print("[训练初始化 4/6] 已关闭内容哈希检查。", flush=True)
    leakage_guard = {
        "image_ids": image_id_guard,
        "content_sha256": content_guard,
    }

    print("[训练初始化 5/6] 检测 CUDA、显存与 AMP 能力...", flush=True)
    device = resolve_device(device_name)
    runtime = configure_runtime(device, deterministic=deterministic)
    amp_dtype = choose_amp_dtype(device, train_config.amp)
    # Windows + CUDA 12.8 上 channels_last 会触发 ptxas JIT 编译的
    # "Memory allocation failure"，故在 nt 上禁用。
    channels_last = bool(
        train_config.channels_last and device.type == "cuda" and os.name != "nt"
    )
    model = SafeBackgroundNet(
        width=model_config.width, embedding_dim=model_config.embedding_dim
    ).to(device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)

    print(
        f"[训练初始化 6/6] 创建 Dataset，并使用 image_batch="
        f"{int(train_config.batch_size)} 启动 DataLoader...",
        flush=True,
    )
    train_dataset = ForegroundPatchDataset(
        train_split, gt, data_config, model_config, train_config, training=True
    )
    if int(train_config.batch_size) < 1:
        raise ValueError(
            f"image_batch 必须为正数，实际配置={train_config.batch_size}"
        )
    batch_size = int(train_config.batch_size)
    workers = resolve_num_workers(train_config.num_workers)
    train_loader = create_loader(
        train_dataset,
        batch_size,
        workers,
        train_config.prefetch_factor,
        device,
        shuffle=True,
    )
    print(
        f"[训练流水线] batch_policy=fixed_no_probe | image_batch={batch_size} | "
        f"effective_patch_batch={batch_size * train_config.patches_per_image} | "
        f"workers={workers} | prefetch={train_config.prefetch_factor} | "
        f"pin_memory={device.type == 'cuda' and os.name != 'nt'} | compact_H2D=uint8 | "
        f"AMP={'off' if amp_dtype is None else str(amp_dtype).split('.')[-1]} | "
        f"channels_last={channels_last}",
        flush=True,
    )
    optimizer_kwargs = {
        "lr": train_config.learning_rate,
        "weight_decay": train_config.weight_decay,
    }
    if device.type == "cuda":
        try:
            optimizer = torch.optim.AdamW(
                model.parameters(), fused=True, **optimizer_kwargs
            )
        except (TypeError, RuntimeError):
            optimizer = torch.optim.AdamW(model.parameters(), **optimizer_kwargs)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), **optimizer_kwargs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, train_config.epochs)
    )
    scaler = _make_grad_scaler(device, amp_dtype)
    resume_path = model_out.with_name(
        f"{model_out.stem}.{TRAINING_ALGORITHM_VERSION}.resume.pt"
    )
    fallback_path = model_out.with_name(f"{model_out.stem}.fallback.pt")
    if training_metrics_csv_path is None:
        training_metrics_csv_path = model_out.with_name(
            f"{model_out.stem}_training_metrics.csv"
        )
    checkpoint_dir = model_out.parent / "checkpoints"
    print(
        f"[Checkpoint] 每个完整 Epoch 的独立 checkpoint 将保存到："
        f"{checkpoint_dir.resolve()}",
        flush=True,
    )
    start_epoch = 1
    best_rank = (0, -1.0, -1.0, -1.0, float("-inf"), -1.0)
    prototypes: PrototypeState | None = None
    history: list[dict] = []
    if train_config.resume and resume_path.is_file():
        try:
            resume = torch.load(resume_path, map_location=device, weights_only=False)
        except TypeError:
            resume = torch.load(resume_path, map_location=device)
        if resume.get("format") != FORMAT_VERSION + "_resume":
            raise ValueError(f"resume checkpoint 格式错误: {resume_path}")
        if resume.get("training_algorithm_version") != TRAINING_ALGORITHM_VERSION:
            raise ValueError(
                f"resume 算法版本不匹配: {resume.get('training_algorithm_version')} "
                f"!= {TRAINING_ALGORITHM_VERSION}"
            )
        model.load_state_dict(resume["model_state"], strict=True)
        optimizer.load_state_dict(resume["optimizer_state"])
        completed_epoch = int(resume["epoch"])
        resume_scheduler_state = resume.get("scheduler_state", {})
        old_planned_total = resume.get("planned_total_epochs")
        if old_planned_total is None:
            old_planned_total = resume_scheduler_state.get("T_max")
        if old_planned_total is not None and int(old_planned_total) != train_config.epochs:
            # The old run was planned for a different total epoch count (e.g. 12 -> 18).
            # Do not blindly reload its old T_max. Keep the checkpoint's current LR and
            # anneal it smoothly to eta_min across the newly remaining epochs.
            remaining_epochs = max(1, train_config.epochs - completed_epoch)
            current_lrs = [float(group["lr"]) for group in optimizer.param_groups]
            for group, current_lr in zip(optimizer.param_groups, current_lrs):
                group["lr"] = current_lr
                group["initial_lr"] = current_lr
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=remaining_epochs
            )
            print(
                f"[Resume] 检测到总 epoch 计划变化：{old_planned_total} -> "
                f"{train_config.epochs}；保留当前 LR，并对剩余 "
                f"{remaining_epochs} 个 epoch 重新做 cosine annealing。",
                flush=True,
            )
        else:
            scheduler.load_state_dict(resume_scheduler_state)
        scaler.load_state_dict(resume["scaler_state"])
        best_rank = tuple(resume.get("best_score", best_rank))
        history = list(resume.get("training_history", []))
        validation_pending = bool(
            history
            and history[-1].get("checkpoint_stage")
            == "training_complete_validation_pending"
        )
        start_epoch = int(resume["epoch"]) + (0 if validation_pending else 1)
        if resume.get("prototypes") is not None:
            prototypes = PrototypeState.from_dict(resume["prototypes"]).to(device)
        if validation_pending:
            history.pop()
            print(
                f"从 {resume_path.resolve()} 恢复：上次 Val 未完成；为保证该 epoch "
                f"拥有完整评估与最佳模型记录，安全重跑 Epoch {start_epoch}。",
                flush=True,
            )
        else:
            print(
                f"从 {resume_path.resolve()} 恢复，下一 epoch={start_epoch}",
                flush=True,
            )

    write_training_metrics_csv(training_metrics_csv_path, history)

    total_started = time.perf_counter()
    stale_epochs = 0
    latest_diagnostics: dict = {}
    latest_compression: dict = {}
    diagnostic_reference_deployment: PrototypeState | None = None
    diagnostic_reference_memory: PrototypeState | None = None
    diagnostic_reference_epoch: int | None = None
    print(
        f"train_images={len(train_split.images)}, val_images={len(val_split.images)}, "
        f"batch={batch_size}, workers={workers}, precision="
        f"{'fp32' if amp_dtype is None else str(amp_dtype).split('.')[-1]}, "
        f"parameters={model_size_parameters(model):,}",
        flush=True,
    )
    for epoch in range(start_epoch, train_config.epochs + 1):
        print(
            f"\n========== Epoch {epoch}/{train_config.epochs} ==========",
            flush=True,
        )
        epoch_stats = train_one_epoch(
            model,
            train_loader,
            device,
            optimizer,
            scaler,
            scheduler,
            prototypes,
            model_config,
            train_config,
            amp_dtype,
            channels_last,
            epoch,
            train_config.epochs,
        )
        clustering_sec = 0.0
        memory_update_sec = 0.0
        should_rebuild = (
            epoch >= train_config.warmup_epochs
            and (
                prototypes is None
                or (epoch - train_config.warmup_epochs)
                % max(1, model_config.prototype_update_every) == 0
            )
        )
        feature_report = {}
        prototype_update_report: dict = {"rebuild": bool(should_rebuild)}
        fresh_prototypes_for_diagnostic: PrototypeState | None = None
        old_prototypes_for_diagnostic = clone_prototype_state(prototypes) if should_rebuild else None
        if should_rebuild:
            print(
                f"[原型更新] Epoch {epoch} 开始采集 GT-confirmed safe background feature...",
                flush=True,
            )
            started = time.perf_counter()
            features, feature_report = collect_safe_background_features(
                model,
                train_loader,
                device,
                model_config,
                amp_dtype,
                channels_last,
                train_config.progress_interval_sec,
            )
            fresh_prototypes = gpu_spherical_kmeans(
                features,
                model_config.k_train,
                model_config.kmeans_iterations,
            )
            fresh_prototypes.source_feature_count = feature_report["source_feature_count"]
            fresh_prototypes.contamination_count = feature_report[
                "foreground_contamination_count"
            ]
            fresh_prototypes_for_diagnostic = clone_prototype_state(fresh_prototypes)
            fresh_diagnostics = prototype_diagnostics(fresh_prototypes)
            prototypes, ema_report = stabilize_prototypes_ema(
                old_prototypes_for_diagnostic,
                fresh_prototypes,
                model_config.prototype_ema_momentum,
            )
            clustering_sec = time.perf_counter() - started
            latest_diagnostics = prototype_diagnostics(prototypes)
            prototype_update_report.update({
                "fresh_diagnostics": fresh_diagnostics,
                "stabilization": ema_report,
                "stabilized_diagnostics": latest_diagnostics,
            })
            print(
                f"[原型更新] K={latest_diagnostics['k']} | "
                f"empty={latest_diagnostics['empty_clusters']} | "
                f"entropy={latest_diagnostics['occupancy_entropy']:.3f} | "
                f"redundant={latest_diagnostics['redundant_pairs_above_0_97']} | "
                f"contamination={latest_diagnostics['foreground_contamination_count']} | "
                f"EMA={'on' if ema_report.get('applied') else 'off'}",
                flush=True,
            )
            del features
            if device.type == "cuda":
                torch.cuda.empty_cache()

        print("[原型压缩] 正在生成轻量 deployment prototypes/memory...", flush=True)
        started = time.perf_counter()
        deployment, memory, latest_compression = (
            compress_prototypes(
                prototypes,
                model_config.k_infer_max,
                model_config.memory_max,
                model_config.merge_similarity,
                model_config.min_cluster_fraction,
            ) if prototypes is not None else (None, None, {})
        )
        if deployment is not None:
            deployment = deployment.to(device)
        if memory is not None:
            memory = memory.to(device)
        memory_update_sec = time.perf_counter() - started
        print(
            f"[原型压缩] 完成 | elapsed={memory_update_sec:.2f}s | "
            f"K_infer={0 if deployment is None else deployment.vectors.shape[0]} | "
            f"memory={0 if memory is None else memory.vectors.shape[0]}",
            flush=True,
        )
        fixed_prototype_metrics: dict = {}
        prototype_swap_metrics: dict = {}
        diagnostic_images = int(train_config.diagnostic_val_images)
        if diagnostic_images > 0 and deployment is not None:
            if diagnostic_reference_deployment is None:
                diagnostic_reference_deployment = clone_prototype_state(deployment)
                diagnostic_reference_memory = clone_prototype_state(memory)
                diagnostic_reference_epoch = epoch
            fixed_prototype_metrics = exact_evaluate(
                model,
                val_split,
                gt,
                device,
                diagnostic_reference_deployment,
                diagnostic_reference_memory,
                model_config,
                decision,
                amp_dtype,
                channels_last,
                max_images=diagnostic_images,
                compute_loss=False,
            )
            fixed_prototype_metrics["reference_prototype_epoch"] = diagnostic_reference_epoch
            print(
                f"[诊断-FixedPrototype] E{epoch} using P@E{diagnostic_reference_epoch} | "
                f"FGerr={100.0 * fixed_prototype_metrics['foreground_to_background_error']:.3f}% | "
                f"BGremove={100.0 * fixed_prototype_metrics['background_removal_rate']:.2f}%",
                flush=True,
            )
            if should_rebuild and fresh_prototypes_for_diagnostic is not None:
                variants: list[tuple[str, PrototypeState | None, PrototypeState | None]] = []
                if old_prototypes_for_diagnostic is not None:
                    old_dep, old_mem, _ = compress_prototypes(
                        old_prototypes_for_diagnostic,
                        model_config.k_infer_max,
                        model_config.memory_max,
                        model_config.merge_similarity,
                        model_config.min_cluster_fraction,
                    )
                    variants.append(("old", old_dep.to(device), None if old_mem is None else old_mem.to(device)))
                fresh_dep, fresh_mem, _ = compress_prototypes(
                    fresh_prototypes_for_diagnostic,
                    model_config.k_infer_max,
                    model_config.memory_max,
                    model_config.merge_similarity,
                    model_config.min_cluster_fraction,
                )
                variants.append(("fresh_kmeans", fresh_dep.to(device), None if fresh_mem is None else fresh_mem.to(device)))
                variants.append(("stabilized_ema", deployment, memory))
                for variant_name, variant_dep, variant_mem in variants:
                    prototype_swap_metrics[variant_name] = exact_evaluate(
                        model,
                        val_split,
                        gt,
                        device,
                        variant_dep,
                        variant_mem,
                        model_config,
                        decision,
                        amp_dtype,
                        channels_last,
                        max_images=diagnostic_images,
                        compute_loss=False,
                    )
                swap_summary = " | ".join(
                    f"{name}:FGerr="
                    f"{100.0 * value['foreground_to_background_error']:.3f}%,"
                    f"BG={100.0 * value['background_removal_rate']:.2f}%"
                    for name, value in prototype_swap_metrics.items()
                )
                print(f"[诊断-PrototypeSwap] {swap_summary}", flush=True)
        # Persist the completed training stage before the longer validation
        # pass. If validation is interrupted, the next run can continue from
        # the following epoch instead of losing the completed epoch.
        pre_val_stats = dict(epoch_stats)
        pre_val_stats.update({
            "epoch": epoch,
            "checkpoint_stage": "training_complete_validation_pending",
            "clustering_sec": clustering_sec,
            "memory_update_sec": memory_update_sec,
        })
        save_resume_checkpoint(
            resume_path,
            model,
            optimizer,
            scheduler,
            scaler,
            epoch,
            best_rank,
            prototypes,
            history + [pre_val_stats],
            train_config.epochs,
        )
        print(
            f"[Checkpoint] 训练阶段已保护：{resume_path.resolve()}；现在开始 Val。",
            flush=True,
        )
        print(f"[Val] 开始评估 Epoch {epoch}...", flush=True)
        val_metrics = exact_evaluate(
            model,
            val_split,
            gt,
            device,
            deployment,
            memory,
            model_config,
            decision,
            amp_dtype,
            channels_last,
            max_images=train_config.max_val_images,
            progress_label=f"Val E{epoch}/{train_config.epochs}",
            progress_interval_sec=train_config.progress_interval_sec,
            loss_patch_size=train_config.patch_size,
            loss_train_config=train_config,
            background_prior_config=background_prior_config,
        )
        print(
            f"[Loss] Epoch {epoch}/{train_config.epochs} | "
            f"train={epoch_stats['loss']:.6f} | "
            f"val={val_metrics['loss']:.6f}",
            flush=True,
        )
        current_rank = _checkpoint_rank(val_metrics, decision)
        epoch_stats.update({
            "epoch": epoch,
            "clustering_sec": clustering_sec,
            "memory_update_sec": memory_update_sec,
            "feature_collection": feature_report,
            "prototype_update": prototype_update_report,
            "fixed_prototype_network_diagnostic": fixed_prototype_metrics,
            "prototype_swap_diagnostic": prototype_swap_metrics,
            "val": val_metrics,
        })
        history.append(epoch_stats)
        write_training_metrics_csv(training_metrics_csv_path, history)
        current_is_feasible = bool(current_rank[0] == 1)
        formal_best_exists = bool(best_rank[0] == 1)
        improved = current_is_feasible and (
            not formal_best_exists or current_rank > best_rank
        )
        fallback_improved = (
            not current_is_feasible
            and not formal_best_exists
            and current_rank > best_rank
        )
        if improved:
            best_rank = current_rank
            stale_epochs = 0
            save_deployment_checkpoint(
                model_out,
                model,
                model_config,
                data_config,
                decision,
                deployment,
                memory,
                calibration={"status": "pending_final_val_calibration"},
                training_summary={
                    "best_epoch": epoch,
                    "best_validation_metrics": val_metrics,
                    "selection_status": "formal_best_feasible",
                    "selection_rule": (
                        "FG recall>=0.98 hard constraint; maximize BG removal"
                    ),
                    "runtime": runtime,
                    "history": history,
                    "train_images": len(train_split.images),
                    "val_images": len(val_split.images),
                    "leakage_guard": leakage_guard,
                    "prototype_diagnostics": latest_diagnostics,
                    "prototype_compression": latest_compression,
                    "training_algorithm_version": TRAINING_ALGORITHM_VERSION,
                },
                postprocess_config=None,
                background_prior_config=background_prior_config,
            )
            print(
                f"[Checkpoint] Epoch {epoch} 指标改善，已保存最佳模型："
                f"{model_out.resolve()}",
                flush=True,
            )
        elif fallback_improved:
            best_rank = current_rank
            stale_epochs = 0
            save_deployment_checkpoint(
                fallback_path,
                model,
                model_config,
                data_config,
                decision,
                deployment,
                memory,
                calibration={"status": "fallback_not_formal_best"},
                training_summary={
                    "fallback_epoch": epoch,
                    "fallback_validation_metrics": val_metrics,
                    "selection_status": "fallback_not_formal_best",
                    "selection_failure": (
                        "foreground_preservation_recall below 0.98"
                    ),
                    "runtime": runtime,
                    "history": history,
                    "train_images": len(train_split.images),
                    "val_images": len(val_split.images),
                    "leakage_guard": leakage_guard,
                    "prototype_diagnostics": latest_diagnostics,
                    "prototype_compression": latest_compression,
                    "training_algorithm_version": TRAINING_ALGORITHM_VERSION,
                },
                postprocess_config=None,
                background_prior_config=background_prior_config,
            )
            print(
                f"[Checkpoint][Fallback] Epoch {epoch} 更接近 {100.0 * MIN_FOREGROUND_RECALL:.1f}% 约束，"
                f"仅保存为 fallback：{fallback_path.resolve()}",
                flush=True,
            )
        else:
            stale_epochs += 1
        save_resume_checkpoint(
            resume_path,
            model,
            optimizer,
            scheduler,
            scaler,
            epoch,
            best_rank,
            prototypes,
            history,
            train_config.epochs,
        )
        epoch_checkpoint = _epoch_checkpoint_path(model_out, epoch)
        save_resume_checkpoint(
            epoch_checkpoint,
            model,
            optimizer,
            scheduler,
            scaler,
            epoch,
            best_rank,
            prototypes,
            history,
            train_config.epochs,
        )
        print(
            f"[Checkpoint] Epoch {epoch}/{train_config.epochs} 完整 checkpoint 已保存："
            f"{epoch_checkpoint.resolve()}",
            flush=True,
        )
        print(
            f"[Checkpoint] 最新续训 checkpoint：{resume_path.resolve()}",
            flush=True,
        )
        selection_state = (
            "formal_best" if improved
            else "fallback" if fallback_improved
            else "unchanged"
        )
        print(
            f"[Epoch摘要] {epoch}/{train_config.epochs} | "
            f"train_loss={epoch_stats['loss']:.6f} | "
            f"val_loss={val_metrics['loss']:.6f} | "
            f"FG保留={_metric_percent(val_metrics, 'foreground_preservation_recall')} | "
            f"BG去除={_metric_percent(val_metrics, 'background_removal_rate')} | "
            f"困难FG={_metric_percent(val_metrics, 'hard_foreground_recall')} | "
            f"selection={selection_state}",
            flush=True,
        )
        completed_epochs = epoch - start_epoch + 1
        planned_epochs = train_config.epochs - start_epoch + 1
        training_elapsed = time.perf_counter() - total_started
        epoch_average = training_elapsed / max(1, completed_epochs)
        training_eta = epoch_average * max(0, planned_epochs - completed_epochs)
        print(
            f"[总训练进度] {completed_epochs}/{planned_epochs} epochs "
            f"({100.0 * completed_epochs / max(1, planned_epochs):.1f}%) | "
            f"已用={_format_duration(training_elapsed)} | "
            f"预计剩余={_format_duration(training_eta)} | "
            f"best={'yes' if improved else 'no'} | stale={stale_epochs}/"
            f"{train_config.early_stopping_patience}",
            flush=True,
        )
        if (
            train_config.early_stopping_patience > 0
            and stale_epochs >= train_config.early_stopping_patience
        ):
            print(f"early stopping: {stale_epochs} epochs 未改善", flush=True)
            break

    if best_rank[0] != 1:
        selection = select_best_checkpoint_record(history, decision)
        fallback_record = selection["fallback"]
        fallback_metrics = None if fallback_record is None else fallback_record["val"]
        failure_report = {
            "status": "no_formal_best_model",
            "message": (
                "No checkpoint satisfies foreground_preservation_recall >= 0.98"
            ),
            "fallback_checkpoint": (
                str(fallback_path.resolve()) if fallback_path.is_file() else None
            ),
            "fallback_epoch": (
                None if fallback_record is None else int(fallback_record["epoch"])
            ),
            "fallback_metrics": fallback_metrics,
            "training_metrics_csv": str(training_metrics_csv_path.resolve()),
        }
        failure_path = model_out.with_name(
            f"{model_out.stem}_selection_failure.json"
        )
        write_json_report(failure_path, failure_report)
        fallback_epoch = failure_report["fallback_epoch"]
        print(
            "[BestModel][FAILED] No checkpoint satisfies "
            "foreground_preservation_recall >= 0.98 | "
            f"fallback_epoch={fallback_epoch} | "
            f"FG保留={_metric_percent(fallback_metrics or {}, 'foreground_preservation_recall')} | "
            f"BG去除={_metric_percent(fallback_metrics or {}, 'background_removal_rate')} | "
            f"report={failure_path.resolve()}",
            flush=True,
        )
        raise RuntimeError(
            "No checkpoint satisfies foreground_preservation_recall >= 0.98; "
            "fallback was reported separately and is not a Best Model"
        )
    if not model_out.is_file():
        raise RuntimeError("存在可行 best rank，但未生成正式 deployment checkpoint")
    (
        best_model,
        best_model_config,
        best_data_config,
        best_decision,
        best_deployment,
        best_memory,
        best_checkpoint,
    ) = load_deployment_checkpoint(model_out, device, channels_last)
    if best_deployment is None:
        raise RuntimeError("最佳模型没有 GT-safe deployment prototypes")
    # 校准断点缓存: 以 resume.pt 指纹 + 校准规模参数标识训练状态
    # (见 _calib_fingerprint; 改变 calibration_max_images / max_val_images
    # 后旧缓存自动失效)。
    calib_fingerprint = (
        _calib_fingerprint(model_out)
        + f"|cmax{int(postprocess_config.calibration_max_images)}"
        + f"|mval{int(train_config.max_val_images)}"
    )
    calib_cache_dir = _calib_cache_dir(model_out)
    full_count = int(best_deployment.vectors.shape[0])
    prototype_counts = sorted({
        max(1, min(full_count, value)) for value in (16, 24, 42, full_count)
    })
    count_analysis: list[dict] = []
    selected_rank = None
    calibrated_decision = best_decision
    selected_deployment = best_deployment
    calibration: dict = {}
    k_cache_path = calib_cache_dir / "k_selection.pkl"
    k_cache = _load_calib_pickle(k_cache_path, calib_fingerprint)
    k_complete = False
    k_done_counts: set[int] = set()
    if k_cache is not None and int(k_cache.get("full_count", -1)) == full_count:
        count_analysis = k_cache["count_analysis"]
        # 阀门/阈值常量可能被用户调整: 恢复缓存时重新固定为当前常量
        # (与 calibrate_decision_from_rows 的行为一致), 避免旧缓存里的旧值
        # 与当前常量不一致导致 DecisionConfig 校验报错。
        decision_payload = dict(k_cache["decision"])
        decision_payload["background_threshold"] = BACKGROUND_THRESHOLD
        decision_payload["min_foreground_recall"] = MIN_FOREGROUND_RECALL
        calibrated_decision = DecisionConfig(**decision_payload)
        calibration = k_cache["calibration"]
        k_done_counts = {int(v) for v in k_cache.get("done_counts", [])}
        if bool(k_cache.get("complete")):
            k_complete = True
            selected_count = int(k_cache["selected_count"])
            best_deployment = subset_prototypes(best_deployment, selected_count)
            print(
                f"[校准续跑] K 选择已缓存: 选中 K={selected_count} "
                f"(跳过 {len(prototype_counts)} 次 Val 扫描)",
                flush=True,
            )
        else:
            # 部分完成(上次中断在某个 K 值上): 恢复当前最优, 继续剩余 K
            selected_rank = tuple(k_cache.get("selected_rank") or ()) or None
            if int(k_cache.get("selected_count", 0)) > 0:
                selected_deployment = subset_prototypes(
                    best_deployment, int(k_cache["selected_count"])
                )
            print(
                f"[校准续跑] K 选择部分缓存: 已完成 K={sorted(k_done_counts)}, "
                f"继续剩余 K={sorted(set(prototype_counts) - k_done_counts)}...",
                flush=True,
            )
    if not k_complete:
        for count in prototype_counts:
            if count in k_done_counts:
                continue
            print(
                f"[Val K选择] 测试 deployment prototype count={count}...",
                flush=True,
            )
            candidate_deployment = subset_prototypes(best_deployment, count)
            rows, collection_runtime = collect_calibration_data(
                best_model,
                val_split,
                gt,
                device,
                candidate_deployment,
                best_memory,
                best_model_config,
                best_decision,
                amp_dtype,
                channels_last,
                max_images=train_config.max_val_images,
                progress_label=f"Val校准 K={count}",
                progress_interval_sec=train_config.progress_interval_sec,
            )
            candidate_decision, candidate_calibration = calibrate_decision_from_rows(
                rows, best_decision, best_model_config.proto_temperature
            )
            candidate_metrics = candidate_calibration["sampled_val_metrics"]
            # Accuracy dominates. Count only resolves effectively equal Pareto points.
            rank = _candidate_rank(candidate_metrics, candidate_decision) + (-count,)
            count_analysis.append({
                "prototype_count": count,
                "sampled_val_metrics": candidate_metrics,
                "fixed_decision_config": asdict(candidate_decision),
                "collection": collection_runtime,
            })
            print(
                f"[Val K选择] K={count} 完成 | "
                f"FG保留={100.0 * candidate_metrics['foreground_preservation_recall']:.3f}% | "
                f"BG去除={100.0 * candidate_metrics['background_removal_rate']:.2f}% | "
                f"retrieval={100.0 * candidate_metrics['retrieval_ratio']:.1f}%",
                flush=True,
            )
            if selected_rank is None or rank > selected_rank:
                selected_rank = rank
                calibrated_decision = candidate_decision
                selected_deployment = candidate_deployment
                calibration = candidate_calibration
            k_done_counts.add(count)
            # 每个 K 值完成后即保存部分缓存: 中断后重跑只重做当前 K
            _save_calib_pickle(k_cache_path, {
                "fingerprint": calib_fingerprint,
                "full_count": full_count,
                "complete": len(k_done_counts) >= len(prototype_counts),
                "done_counts": sorted(k_done_counts),
                "count_analysis": count_analysis,
                "selected_rank": (
                    list(selected_rank) if selected_rank is not None else []
                ),
                "decision": asdict(calibrated_decision),
                "calibration": calibration,
                "selected_count": int(selected_deployment.vectors.shape[0]),
            })
        best_deployment = selected_deployment
    calibration["prototype_count_analysis"] = count_analysis
    calibration["selected_prototype_count"] = int(
        best_deployment.vectors.shape[0]
    )
    print("[Val ROI校准] 开始校准 min area、稳健 confidence statistic、c0 与 beta...", flush=True)
    calib_result_path = calib_cache_dir / "calib_result.pkl"
    calib_result_cache = _load_calib_pickle(calib_result_path, calib_fingerprint)
    if calib_result_cache is not None:
        calibrated_postprocess = PostProcessConfig(
            **calib_result_cache["postprocess"]
        )
        postprocess_calibration = calib_result_cache["calibration"]
        print(
            "[校准续跑] ROI 校准结果已缓存, 跳过 CCA/ConfidenceROI 扫描",
            flush=True,
        )
    else:
        calibrated_postprocess, postprocess_calibration = calibrate_postprocessing(
            best_model,
            val_split,
            gt,
            device,
            best_deployment,
            best_memory,
            best_model_config,
            calibrated_decision,
            postprocess_config,
            amp_dtype,
            channels_last,
            progress_interval_sec=train_config.progress_interval_sec,
            cache_dir=calib_cache_dir,
            fingerprint=calib_fingerprint,
        )
        _save_calib_pickle(calib_result_path, {
            "fingerprint": calib_fingerprint,
            "postprocess": asdict(calibrated_postprocess),
            "calibration": postprocess_calibration,
        })
    calibration["postprocess_calibration"] = postprocess_calibration
    recheck_path = calib_cache_dir / "final_recheck.pkl"
    recheck_cache = _load_calib_pickle(recheck_path, calib_fingerprint)
    if recheck_cache is not None:
        exact_val = recheck_cache["exact_val"]
        print("[校准续跑] 最终 Val 复核已缓存, 跳过", flush=True)
    else:
        exact_val = exact_evaluate(
            best_model,
            val_split,
            gt,
            device,
            best_deployment,
            best_memory,
            best_model_config,
            calibrated_decision,
            amp_dtype,
            channels_last,
            max_images=train_config.max_val_images,
            progress_label=f"最终Val复核(fixed-{BACKGROUND_THRESHOLD:.2f})",
            progress_interval_sec=train_config.progress_interval_sec,
            loss_patch_size=train_config.patch_size,
            loss_train_config=train_config,
            postprocess_config=calibrated_postprocess,
            background_prior_config=background_prior_config,
        )
        _save_calib_pickle(recheck_path, {
            "fingerprint": calib_fingerprint,
            "exact_val": exact_val,
        })
    calibration["exact_val_metrics"] = exact_val
    if (
        float(exact_val["foreground_preservation_recall"])
        < calibrated_decision.min_foreground_recall
    ):
        raise RuntimeError(
            f"最终 Val 复核未满足 foreground_preservation_recall >= "
            f"{MIN_FOREGROUND_RECALL:.3f}；拒绝发布 Best Model"
            "拒绝发布 Best Model"
        )
    formal_selection = select_best_checkpoint_record(history, calibrated_decision)
    selected_record = formal_selection["best"]
    if selected_record is None:
        raise AssertionError("formal best disappeared from completed training history")
    expected_best_epoch = int(selected_record["epoch"])
    saved_best_epoch = int(
        best_checkpoint.get("training_summary", {}).get("best_epoch", -1)
    )
    if saved_best_epoch != expected_best_epoch:
        raise AssertionError(
            f"saved Best epoch={saved_best_epoch} != strict selection epoch={expected_best_epoch}"
        )
    training_summary = dict(best_checkpoint.get("training_summary", {}))
    training_summary.update({
        "best_epoch": expected_best_epoch,
        "best_validation_metrics": selected_record["val"],
        "best_model_constraint_satisfied": True,
        "best_model_selection": formal_selection["selection_rule"],
        "history": history,
        "total_wall_sec": time.perf_counter() - total_started,
        "batch_size": batch_size,
        "batch_policy": f"image_batch_{batch_size}_no_probe",
        "patch_size": train_config.patch_size,
        "precision": "fp32" if amp_dtype is None else str(amp_dtype).split(".")[-1],
        "num_workers": workers,
        "checkpoint_dir": str(checkpoint_dir.resolve()),
        "training_metrics_csv": str(training_metrics_csv_path.resolve()),
        "training_metrics_columns": list(TRAINING_METRICS_FIELDS),
        "postprocess_config": asdict(calibrated_postprocess),
    })
    save_deployment_checkpoint(
        model_out,
        best_model,
        best_model_config,
        best_data_config,
        calibrated_decision,
        best_deployment,
        best_memory,
        calibration,
        training_summary,
        postprocess_config=calibrated_postprocess,
        background_prior_config=background_prior_config,
    )
    public_training_summary = dict(training_summary)
    if public_training_summary.get("leakage_guard") is not None:
        public_training_summary["leakage_guard"] = _leakage_guard_json_summary(
            public_training_summary["leakage_guard"]
        )
    result = {
        "model": str(model_out.resolve()),
        "model_mb": model_out.stat().st_size / 1024 ** 2,
        "validation": exact_val,
        "calibration": calibration,
        "training": public_training_summary,
        "epochs_trained_this_run": max(0, train_config.epochs - start_epoch + 1),
        "checkpoint_dir": str(checkpoint_dir.resolve()),
        "training_metrics_csv": str(training_metrics_csv_path.resolve()),
        "baseline_backup": (
            None if baseline_backup_path is None else str(baseline_backup_path.resolve())
        ),
    }
    training_report_path = model_out.with_name(
        f"{model_out.stem}_training_report.json"
    )
    result["training_report"] = str(training_report_path.resolve())
    write_json_report(training_report_path, result)
    roi_metrics = exact_val.get("postprocess_metrics", {})
    print(
        f"[训练完成] best_epoch={expected_best_epoch} | "
        f"FG保留={_metric_percent(selected_record['val'], 'foreground_preservation_recall')} | "
        f"BG去除={_metric_percent(selected_record['val'], 'background_removal_rate')} | "
        f"model={model_out.resolve()}",
        flush=True,
    )
    print(
        f"[ROI摘要] count={int(roi_metrics.get('final_roi_count', 0)):,} | "
        f"mean_expand={float(roi_metrics.get('mean_area_expansion_ratio', 1.0)):.4f}x | "
        f"max_expand={float(roi_metrics.get('max_area_expansion_ratio', 1.0)):.4f}x | "
        f"post={float(roi_metrics.get('postprocess_latency_mean_ms', 0.0)):.3f}ms | "
        f"report={training_report_path.resolve()}",
        flush=True,
    )
    return result


def benchmark_model(
    model_path: Path,
    input_path: Path,
    device_name: str,
    warmup: int,
    repeats: int,
    no_amp: bool,
) -> dict:
    require_torch()
    require_cv2()
    device = resolve_device(device_name)
    runtime = configure_runtime(device)
    channels_last = device.type == "cuda" and os.name != "nt"
    model, model_config, _, decision, prototypes, memory, checkpoint = (
        load_deployment_checkpoint(model_path, device, channels_last)
    )
    postprocess_payload = checkpoint.get("postprocess_config")
    frozen_postprocess = (
        None if postprocess_payload is None
        else PostProcessConfig(**postprocess_payload)
    )
    if frozen_postprocess is not None:
        frozen_postprocess.validate()
    amp_dtype = choose_amp_dtype(device, not no_amp)
    if input_path.is_dir():
        images = list_images(input_path)
        if not images:
            raise RuntimeError(f"benchmark 目录没有图片: {input_path}")
        image_path = images[0]
    else:
        image_path = input_path
    bgr = imread_unicode(image_path)
    for _ in range(max(0, warmup)):
        infer_image(
            model, bgr, device, prototypes, memory, model_config,
            decision, amp_dtype, channels_last
        )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    latencies = []
    postprocess_latencies = []
    retrieval_count = 0
    for _ in range(max(1, repeats)):
        maps, latency = infer_image(
            model, bgr, device, prototypes, memory, model_config,
            decision, amp_dtype, channels_last
        )
        latencies.append(latency * 1000.0)
        if frozen_postprocess is not None:
            post = postprocess_candidate_mask(
                ~np.asarray(maps["safe_background"], dtype=bool),
                np.asarray(maps["foreground_probability"], dtype=np.float32),
                frozen_postprocess,
            )
            postprocess_latencies.append(1000.0 * float(post["latency_sec"]))
        retrieval_count += int(maps["retrieval_used"])
    memory_bytes = 0 if memory is None else sum(
        value.numel() * value.element_size()
        for value in (memory.vectors, memory.radii, memory.occupancy, memory.variance)
    )
    result = {
        "image": str(image_path),
        "shape_hw": list(bgr.shape[:2]),
        "device": runtime,
        "batch": 1,
        "warmup": warmup,
        "repeats": repeats,
        "latency_mean_ms": statistics.mean(latencies),
        "latency_median_ms": statistics.median(latencies),
        "latency_p95_ms": float(np.percentile(latencies, 95)),
        "throughput_images_per_sec": 1000.0 / statistics.mean(latencies),
        "inference_peak_vram_mb": (
            torch.cuda.max_memory_allocated(device) / 1024 ** 2
            if device.type == "cuda" else 0.0
        ),
        "model_size_mb": model_path.stat().st_size / 1024 ** 2,
        "model_parameters": model_size_parameters(model),
        "prototype_count": 0 if prototypes is None else int(prototypes.vectors.shape[0]),
        "memory_count": 0 if memory is None else int(memory.vectors.shape[0]),
        "memory_size_mb": memory_bytes / 1024 ** 2,
        "retrieval_ratio": retrieval_count / max(1, repeats),
        "postprocess_latency_mean_ms": (
            statistics.mean(postprocess_latencies) if postprocess_latencies else 0.0
        ),
        "postprocess_latency_p95_ms": (
            float(np.percentile(postprocess_latencies, 95))
            if postprocess_latencies else 0.0
        ),
    }
    print(
        f"[Benchmark] mean={result['latency_mean_ms']:.3f}ms | "
        f"p95={result['latency_p95_ms']:.3f}ms | "
        f"throughput={result['throughput_images_per_sec']:.2f} images/s | "
        f"post={result['postprocess_latency_mean_ms']:.3f}ms | "
        f"model={result['model_size_mb']:.2f}MiB",
        flush=True,
    )
    return result


def build_output_label_map(
    maps: dict[str, np.ndarray | float | bool],
    decision: DecisionConfig,
) -> np.ndarray:
    """Build the original {-1,0,1} label image without changing decisions.

    -1 / black: preserved uncertain or possible foreground;
     0 / blue: safe background accepted by the fast base path;
     1 / yellow: safe background that needed bounded memory assistance.
    """
    safe = np.asarray(maps["safe_background"], dtype=bool)
    base = np.asarray(maps["base_background_confidence"], dtype=np.float32)
    foreground = np.asarray(maps["foreground_probability"], dtype=np.float32)
    if safe.shape != base.shape or safe.shape != foreground.shape:
        raise ValueError(
            f"输出 map 尺寸不一致: safe={safe.shape}, base={base.shape}, "
            f"foreground={foreground.shape}"
        )
    base_safe = (
        (base >= BACKGROUND_THRESHOLD)
        & (foreground < decision.foreground_veto_threshold)
        & (base - foreground >= decision.uncertainty_margin)
    )
    label_map = np.full(safe.shape, -1, dtype=np.int8)
    label_map[safe & base_safe] = 0
    label_map[safe & ~base_safe] = 1
    return label_map


def labels_to_output_image(label_map: np.ndarray) -> np.ndarray:
    label_map = np.asarray(label_map)
    values = {int(value) for value in np.unique(label_map)}
    if not values.issubset({-1, 0, 1}):
        raise ValueError(f"输出标签包含非法值: {sorted(values)}")
    palette = np.array([BLACK_BGR, BLUE_BGR, YELLOW_BGR], dtype=np.uint8)
    return palette[label_map.astype(np.int16) + 1]


def labels_to_real_output(
    original_bgr: np.ndarray,
    label_map: np.ndarray,
) -> np.ndarray:
    if original_bgr.shape[:2] != label_map.shape:
        raise ValueError(
            f"原图尺寸 {original_bgr.shape[:2]} 与标签尺寸 {label_map.shape} 不一致"
        )
    output = np.empty_like(original_bgr)
    output[:] = REAL_BACKGROUND_BGR
    keep = label_map < 0
    output[keep] = original_bgr[keep]
    return output


def compute_output_txt_columns(
    label_map: np.ndarray,
    maps: dict[str, np.ndarray | float | bool],
    decision: DecisionConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the original six TXT columns for every final black pixel."""
    y, x = np.nonzero(label_map < 0)
    if len(x) == 0:
        empty_i = np.empty(0, dtype=np.int32)
        empty_f = np.empty(0, dtype=np.float64)
        empty_b = np.empty(0, dtype=np.uint8)
        return empty_i, empty_i.copy(), empty_f, empty_f.copy(), empty_f.copy(), empty_b
    nearest_similarity = np.asarray(
        maps["prototype_similarity"], dtype=np.float64
    )
    second_similarity = np.asarray(
        maps["secondary_prototype_similarity"], dtype=np.float64
    )
    foreground_probability = np.asarray(
        maps["foreground_probability"], dtype=np.float64
    )
    if (
        nearest_similarity.shape != label_map.shape
        or second_similarity.shape != label_map.shape
        or foreground_probability.shape != label_map.shape
    ):
        raise ValueError("TXT feature map 与最终标签尺寸不一致")
    # Cosine distance lies in [0,2]. d0 is nearest, d1 is second nearest.
    d0 = np.clip(1.0 - nearest_similarity[y, x], 0.0, 2.0)
    d1 = np.clip(1.0 - second_similarity[y, x], 0.0, 2.0)
    d1 = np.maximum(d1, d0)
    margin = (d1 - d0) / (d0 + d1 + OUTPUT_MARGIN_EPS)
    margin = np.clip(margin, 0.0, 1.0)
    raw_unclassified = (
        foreground_probability[y, x] >= decision.foreground_veto_threshold
    ).astype(np.uint8)
    return (
        x.astype(np.int32, copy=False),
        y.astype(np.int32, copy=False),
        d0,
        d1,
        margin,
        raw_unclassified,
    )


def compute_output_txt_columns_grid(
    label_map: np.ndarray,
    maps: dict[str, np.ndarray | float | bool],
    decision: DecisionConfig,
    grid_max_side: int,
    checkerboard: bool = True,
) -> tuple[np.ndarray, ...]:
    """在「最长边 grid_max_side 的降采样网格」上计算六列 TXT 数据。

    SeaDroneSee 4K 适配：全分辨率逐像素 TXT 每图可上百 MB（8.3M 像素），
    落盘不可行。这里把证据图按块（block）降采样到最长边 grid_max_side 的网格：
      - 候选判定：块内任一像素为候选(label<0)则该网格点候选（等效 max-pool，
        小目标不会因降采样丢失）；
      - d0/d1/margin/raw 取块中心像素的原始证据（block 尺寸 ≤4×4，特征步长 4，
        与块内各点证据几乎一致）；
      - checkerboard=True 时只保留 x、y 均为偶数的网格点（全网格的 1/4、
        棋盘格的 1/2，SeaDroneSee 4K 减半采样：txt 体积直接减半；下游软置信度
        先验用迭代 4 邻域 max 补全，候选块经 max-pool 判定不会整体丢失）。
    返回 (gx, gy, d0, d1, margin, raw, meta) —— 前六列与全分辨率版本语义相同，
    坐标是网格坐标；meta 含 (image_h, image_w, grid_h, grid_w, crop_h, crop_w)。
    """
    h, w = label_map.shape
    scale = min(1.0, float(grid_max_side) / max(h, w))
    gh = max(1, int(round(h * scale)))
    gw = max(1, int(round(w * scale)))
    bh = max(1, h // gh)
    bw = max(1, w // gw)
    crop_h, crop_w = gh * bh, gw * bw
    block = label_map[:crop_h, :crop_w].reshape(gh, bh, gw, bw)
    candidate_grid = np.asarray((block < 0).any(axis=(1, 3)))
    ys = np.arange(gh) * bh + bh // 2
    xs = np.arange(gw) * bw + bw // 2
    nearest_similarity = np.asarray(
        maps["prototype_similarity"], dtype=np.float64
    )[:crop_h, :crop_w]
    second_similarity = np.asarray(
        maps["secondary_prototype_similarity"], dtype=np.float64
    )[:crop_h, :crop_w]
    foreground_probability = np.asarray(
        maps["foreground_probability"], dtype=np.float64
    )[:crop_h, :crop_w]
    nsim = nearest_similarity[ys[:, None], xs[None, :]]
    ssim = second_similarity[ys[:, None], xs[None, :]]
    fprob = foreground_probability[ys[:, None], xs[None, :]]
    gyy, gxx = np.nonzero(candidate_grid)
    d0 = np.clip(1.0 - nsim[gyy, gxx], 0.0, 2.0)
    d1 = np.clip(1.0 - ssim[gyy, gxx], 0.0, 2.0)
    d1 = np.maximum(d1, d0)
    margin = np.clip((d1 - d0) / (d0 + d1 + OUTPUT_MARGIN_EPS), 0.0, 1.0)
    raw_unclassified = (
        fprob[gyy, gxx] >= decision.foreground_veto_threshold
    ).astype(np.uint8)
    if checkerboard:
        # SeaDroneSee 4K 减半采样: 只保留 x、y 均为偶数的网格点(全网格 1/4)
        keep = ((gxx & 1) == 0) & ((gyy & 1) == 0)
        gyy, gxx = gyy[keep], gxx[keep]
        d0, d1, margin, raw_unclassified = (
            d0[keep], d1[keep], margin[keep], raw_unclassified[keep],
        )
    meta = (h, w, gh, gw, crop_h, crop_w)
    return (
        gxx.astype(np.int32),
        gyy.astype(np.int32),
        d0,
        d1,
        margin,
        raw_unclassified,
        meta,
    )


def write_output_txt(
    path: Path,
    image_path: Path,
    label_map: np.ndarray,
    maps: dict[str, np.ndarray | float | bool],
    decision: DecisionConfig,
    prototype_count: int,
    grid_max_side: int = 0,
    checkerboard: bool = True,
) -> int:
    """Write AS（data）using the original filename and six-column layout.

    grid_max_side > 0 时在降采样网格上写出（SeaDroneSee 4K 适配），
    grid_max_side <= 0 时保持原全分辨率行为。
    """
    if grid_max_side > 0:
        x, y, d0, d1, margin, raw_unclassified, meta = (
            compute_output_txt_columns_grid(
                label_map, maps, decision, grid_max_side, checkerboard
            )
        )
        image_h, image_w, grid_h, grid_w, crop_h, crop_w = meta
    else:
        x, y, d0, d1, margin, raw_unclassified = compute_output_txt_columns(
            label_map, maps, decision
        )
        image_h, image_w = label_map.shape
        grid_h, grid_w = label_map.shape
        crop_h, crop_w = label_map.shape
    count = len(x)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"image={image_path.name}\n"
        f"background_k={int(prototype_count)}\n"
        f"image_w={int(image_w)}\n"
        f"image_h={int(image_h)}\n"
        f"grid_w={int(grid_w)}\n"
        f"grid_h={int(grid_h)}\n"
        f"grid_max_side={int(grid_max_side)}\n"
        f"crop_w={int(crop_w)}\n"
        f"crop_h={int(crop_h)}\n"
        f"sampling={'quarter_grid_even_xy' if (grid_max_side > 0 and checkerboard) else 'full_grid'}\n"
        "coordinate_system=x_is_column_y_is_row_0_based_grid_coords\n"
        "source=gt_safe_background_compressed_prototype_student\n"
        "feature_space=normalized_embedding_cosine_distance\n"
        "d0=cosine_distance_to_nearest_deployment_background_prototype\n"
        "d1=cosine_distance_to_second_nearest_prototype;for_K1_d1_equals_d0\n"
        f"margin=(d1-d0)/(d0+d1+eps), eps={OUTPUT_MARGIN_EPS:.12g}\n"
        "margin_interpretation=0_similar_nearest_two;1_clear_nearest_prototype\n"
        "raw_unclassified=1_foreground_veto_triggered;0_preserved_by_uncertainty\n"
        f"final_black_pixel_count={count}\n"
        "columns=x\ty\td0\td1\tmargin\traw_unclassified"
    )
    if count == 0:
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("w", encoding="utf-8", newline="\n") as stream:
            for line in header.splitlines():
                stream.write("# " + line + "\n")
        os.replace(tmp, path)
        return 0
    data = np.column_stack((x, y, d0, d1, margin, raw_unclassified))
    # 原子落盘(临时文件+替换): 中断不会留下半截 txt, 续跑判断「存在即完成」安全
    tmp = path.with_name(path.name + ".tmp")
    np.savetxt(
        str(tmp),
        data,
        fmt=("%d", "%d", "%.6f", "%.6f", "%.9f", "%d"),
        delimiter="\t",
        header=header,
        comments="# ",
        encoding="utf-8",
    )
    os.replace(tmp, path)
    return int(count)


def write_original_output_triplet(
    original_bgr: np.ndarray,
    image_path: Path,
    label_map: np.ndarray,
    maps: dict[str, np.ndarray | float | bool],
    decision: DecisionConfig,
    prototype_count: int,
    output_path: Path,
    real_output_path: Path,
    data_output_path: Path,
    grid_max_side: int = 0,
    checkerboard: bool = True,
) -> int:
    """Write exactly the original label PNG, real PNG and data TXT outputs."""
    imwrite_unicode(output_path, labels_to_output_image(label_map))
    imwrite_unicode(
        real_output_path, labels_to_real_output(original_bgr, label_map)
    )
    return write_output_txt(
        data_output_path,
        image_path,
        label_map,
        maps,
        decision,
        prototype_count,
        grid_max_side=grid_max_side,
        checkerboard=checkerboard,
    )


def _assert_hidden_split_not_in_training(
    checkpoint: dict,
    split: SplitIndex,
    training_reference_paths: Sequence[Path] | None = None,
) -> None:
    """Reject confirmed hidden/train overlap without reading hidden-test GT.

    The checkpoint guard is a Bloom filter, so a positive result only means
    "possibly present".  When exact train/val paths from the already-verified
    one-click input check are available, use them to confirm Bloom candidates.
    This preserves the compact checkpoint guard without treating a Bloom false
    positive as a real data leak.
    """
    summary = checkpoint.get("training_summary", {})
    guard = summary.get("leakage_guard")
    if not guard or "image_ids" not in guard:
        raise ValueError(
            "checkpoint 缺少 train/val leakage guard；无法安全运行隐藏测试集。"
        )

    image_guard = guard["image_ids"]
    possible_name_overlap = [
        path for path in split.images
        if bloom_filter_contains(image_guard, path.name.casefold())
    ]
    reference_paths = (
        None if training_reference_paths is None
        else tuple(Path(path) for path in training_reference_paths)
    )
    if reference_paths is not None:
        exact_training_ids: dict[str, Path] = {}
        for path in reference_paths:
            key = path.name.casefold()
            previous = exact_training_ids.get(key)
            if previous is not None and previous != path:
                raise ValueError(
                    "精确 train/val 防泄漏清单存在重复 ImageId: "
                    f"{previous} <-> {path}"
                )
            exact_training_ids[key] = path
        expected_count = int(image_guard.get("item_count", -1))
        if expected_count >= 0 and len(exact_training_ids) != expected_count:
            raise ValueError(
                "当前 train/val 精确清单与 checkpoint 防泄漏清单数量不一致："
                f"exact={len(exact_training_ids)}, checkpoint={expected_count}"
            )
        # Confirm that the supplied exact reference really belongs to this
        # checkpoint. Bloom filters have no false negatives when intact.
        for key, path in exact_training_ids.items():
            if not bloom_filter_contains(image_guard, key):
                raise ValueError(
                    "当前 train/val 精确清单与 checkpoint 不匹配；"
                    f"首个不匹配 ImageId: {path}"
                )
        confirmed_name_overlap = [
            path for path in possible_name_overlap
            if path.name.casefold() in exact_training_ids
        ]
        if confirmed_name_overlap:
            raise ValueError(
                "隐藏测试集与 checkpoint 的 train/val ImageId 确认重叠: "
                f"{[str(path) for path in confirmed_name_overlap[:8]]}"
            )
    elif possible_name_overlap:
        raise ValueError(
            "checkpoint Bloom Filter 命中潜在 train/val ImageId，但缺少精确 "
            "train/val 文件清单，无法安全确认是否为假阳性: "
            f"{[str(path) for path in possible_name_overlap[:8]]}"
        )

    content_guard = guard.get("content_sha256")
    if content_guard:
        possible_content_overlap = [
            path for path in split.images
            if bloom_filter_contains(content_guard, _sha256(path))
        ]
        if possible_content_overlap and reference_paths is not None:
            reference_by_size: dict[int, list[Path]] = defaultdict(list)
            for path in reference_paths:
                reference_by_size[path.stat().st_size].append(path)
            digest_cache: dict[Path, str] = {}
            confirmed_content_overlap: list[Path] = []
            for hidden_path in possible_content_overlap:
                hidden_digest = _sha256(hidden_path)
                for reference_path in reference_by_size.get(
                    hidden_path.stat().st_size, []
                ):
                    reference_digest = digest_cache.get(reference_path)
                    if reference_digest is None:
                        reference_digest = _sha256(reference_path)
                        digest_cache[reference_path] = reference_digest
                    if reference_digest == hidden_digest:
                        confirmed_content_overlap.append(hidden_path)
                        break
            if confirmed_content_overlap:
                raise ValueError(
                    "隐藏测试集含与 checkpoint train/val 字节确认相同的图片: "
                    f"{[str(path) for path in confirmed_content_overlap[:8]]}"
                )
        elif possible_content_overlap:
            raise ValueError(
                "checkpoint Bloom Filter 命中潜在重复图片，但缺少精确 train/val "
                "文件清单，无法安全确认是否为假阳性: "
                f"{[str(path) for path in possible_content_overlap[:8]]}"
            )


def run_inference_directory(
    model_path: Path,
    input_path: Path,
    output_dir: Path,
    real_output_dir: Path,
    data_output_dir: Path,
    device_name: str,
    no_amp: bool,
    progress_interval_sec: float = 5.0,
    post_output_dir: Path | None = None,
    post_real_output_dir: Path | None = None,
    roi_output_dir: Path | None = None,
    summary_csv_path: Path | None = None,
    progress_label: str = "结果输出",
    enforce_training_leakage_guard: bool = False,
    max_images: int = 0,
    training_reference_paths: Sequence[Path] | None = None,
    resume_existing: bool = False,
) -> dict:
    """Run label-free frozen-model inference and optionally write one CSV row/image.

    This function never reads GT.  The CSV is an inference manifest, not a GT
    evaluation file: it records predicted safe/candidate ratios, confidence
    summaries, retrieval use, latency and output paths.
    """
    require_torch()
    require_cv2()
    device = resolve_device(device_name)
    configure_runtime(device)
    channels_last = device.type == "cuda" and os.name != "nt"
    model, model_config, _, decision, prototypes, memory, checkpoint = (
        load_deployment_checkpoint(model_path, device, channels_last)
    )
    postprocess_payload = checkpoint.get("postprocess_config")
    if postprocess_payload is None:
        raise ValueError(
            "checkpoint 缺少已校准的 confidence-adaptive ROI 配置；"
            "拒绝输出碎片化 pixel mask"
        )
    frozen_postprocess = PostProcessConfig(**postprocess_payload)
    frozen_postprocess.validate()
    if not frozen_postprocess.is_frozen():
        raise ValueError("checkpoint 中的 ROI 配置尚未完成 Val 校准")
    amp_dtype = choose_amp_dtype(device, not no_amp)
    if input_path.is_file():
        images, root = [input_path], input_path.parent
        split_for_guard = SplitIndex(
            name="hidden", root=input_path.parent, images=images,
            by_image_id={input_path.name.casefold(): input_path},
        )
    else:
        split_for_guard = build_split_index("hidden", input_path)
        images, root = list(split_for_guard.images), input_path
        excluded = tuple(
            path.resolve()
            for path in (
                output_dir, real_output_dir, data_output_dir,
                post_output_dir, post_real_output_dir, roi_output_dir,
            )
            if path is not None
        )
        filtered = []
        for path in images:
            resolved = path.resolve()
            if any(
                resolved == output or output in resolved.parents
                for output in excluded
            ):
                continue
            filtered.append(path)
        images = filtered
        if len(images) != len(split_for_guard.images):
            split_for_guard = SplitIndex(
                name=split_for_guard.name,
                root=split_for_guard.root,
                images=images,
                by_image_id={path.name.casefold(): path for path in images},
            )
    if max_images > 0:
        images = images[: int(max_images)]
        split_for_guard = SplitIndex(
            name=split_for_guard.name,
            root=split_for_guard.root,
            images=images,
            by_image_id={path.name.casefold(): path for path in images},
        )
    if not images:
        raise RuntimeError(f"没有推理图片: {input_path}")
    if enforce_training_leakage_guard:
        _assert_hidden_split_not_in_training(
            checkpoint,
            split_for_guard,
            training_reference_paths=training_reference_paths,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    real_output_dir.mkdir(parents=True, exist_ok=True)
    data_output_dir.mkdir(parents=True, exist_ok=True)
    if roi_output_dir is not None:
        roi_output_dir.mkdir(parents=True, exist_ok=True)
    if summary_csv_path is not None:
        summary_csv_path.parent.mkdir(parents=True, exist_ok=True)

    latencies: list[float] = []
    data_points = 0
    safe_ratio_sum = 0.0
    candidate_ratio_sum = 0.0
    retrieval_count = 0
    raw_component_count = 0
    tiny_component_removed_count = 0
    final_roi_count = 0
    base_roi_area_sum = 0
    final_roi_area_sum = 0
    area_expansion_ratios: list[float] = []
    postprocess_latencies: list[float] = []
    progress_started = time.perf_counter()
    last_progress = progress_started
    prototype_count = (
        0 if prototypes is None else int(prototypes.vectors.shape[0])
    )
    csv_fields = [
        "ImageId", "height", "width", "safe_background_ratio",
        "candidate_ratio", "background_confidence_mean",
        "base_background_confidence_mean", "foreground_probability_mean",
        "prototype_similarity_mean", "memory_similarity_mean", "complexity",
        "retrieval_used", "latency_ms", "candidate_pixel_count",
        "label_png", "real_png", "data_txt",
    ]
    csv_stream = None
    csv_writer = None
    try:
        if summary_csv_path is not None:
            csv_stream = summary_csv_path.open(
                "w", encoding="utf-8-sig", newline=""
            )
            csv_writer = csv.DictWriter(csv_stream, fieldnames=csv_fields)
            csv_writer.writeheader()

        for image_index, path in enumerate(images, start=1):
            relative = path.relative_to(root)
            if resume_existing and (
                data_output_dir / relative.parent / f"{path.stem}.txt"
            ).is_file():
                continue  # 断点续跑: 该图输出已存在, 跳过
            bgr = imread_unicode(path)
            maps, latency = infer_image(
                model, bgr, device, prototypes, memory, model_config,
                decision, amp_dtype, channels_last
            )
            raw_label_map = build_output_label_map(maps, decision)
            raw_candidate = raw_label_map < 0
            post = postprocess_candidate_mask(
                raw_candidate,
                np.asarray(maps["foreground_probability"], dtype=np.float32),
                frozen_postprocess,
            )
            final_candidate = np.asarray(post["final_candidate_mask"], dtype=bool)
            label_map = raw_label_map.copy()
            # Tiny candidates become background; every retained candidate pixel
            # belongs to a complete axis-aligned final ROI.
            label_map[raw_candidate & ~final_candidate] = 0
            label_map[final_candidate] = -1
            relative = path.relative_to(root)
            output_path = output_dir / relative.parent / f"{path.stem}.png"
            real_output_path = (
                real_output_dir / relative.parent
                / f"{path.stem}{REAL_OUTPUT_SUFFIX}"
            )
            data_output_path = (
                data_output_dir / relative.parent / f"{path.stem}.txt"
            )
            candidate_pixel_count = write_original_output_triplet(
                bgr,
                path,
                label_map,
                maps,
                decision,
                prototype_count,
                output_path,
                real_output_path,
                data_output_path,
                grid_max_side=TXT_GRID_MAX_SIDE,
                checkerboard=True,
            )
            data_points += candidate_pixel_count

            raw_component_count += int(post["raw_component_count"])
            tiny_component_removed_count += int(
                post["tiny_component_removed_count"]
            )
            final_roi_count += int(post["final_roi_count"])
            base_roi_area_sum += int(sum(
                roi["base_area"] for roi in post["rois"]
            ))
            final_roi_area_sum += int(sum(
                roi["final_area"] for roi in post["rois"]
            ))
            area_expansion_ratios.extend(
                float(roi["area_scale"]) for roi in post["rois"]
            )
            postprocess_latencies.append(1000.0 * float(post["latency_sec"]))

            if roi_output_dir is not None:
                roi_image = bgr.copy()
                for roi in post["rois"]:
                    cv2.rectangle(
                        roi_image,
                        (int(roi["base_x"]), int(roi["base_y"])),
                        (
                            int(roi["base_x"] + roi["base_width"] - 1),
                            int(roi["base_y"] + roi["base_height"] - 1),
                        ),
                        (255, 0, 0),
                        1,
                    )
                    cv2.rectangle(
                        roi_image,
                        (int(roi["final_x"]), int(roi["final_y"])),
                        (
                            int(roi["final_x"] + roi["final_width"] - 1),
                            int(roi["final_y"] + roi["final_height"] - 1),
                        ),
                        (0, 255, 0),
                        1,
                    )
                roi_image_path = roi_output_dir / relative.parent / f"{path.stem}.png"
                roi_json_path = roi_output_dir / relative.parent / f"{path.stem}.json"
                imwrite_unicode(roi_image_path, roi_image)
                roi_json_path.parent.mkdir(parents=True, exist_ok=True)
                roi_json_path.write_text(
                    json.dumps({
                        "image": path.name,
                        "legend_bgr": {
                            "base_roi": [255, 0, 0],
                            "final_roi": [0, 255, 0],
                        },
                        "raw_component_count": post["raw_component_count"],
                        "tiny_component_removed_count": post[
                            "tiny_component_removed_count"
                        ],
                        "final_roi_count": post["final_roi_count"],
                        "postprocess_latency_ms": 1000.0 * float(post["latency_sec"]),
                        "rois": post["rois"],
                    }, ensure_ascii=False, indent=2, default=_json_default),
                    encoding="utf-8",
                )

            candidate = final_candidate
            safe = ~candidate
            safe_ratio = float(safe.mean())
            candidate_ratio = float(candidate.mean())
            safe_ratio_sum += safe_ratio
            candidate_ratio_sum += candidate_ratio
            retrieval_used = bool(maps["retrieval_used"])
            retrieval_count += int(retrieval_used)
            latency_ms = 1000.0 * float(latency)
            latencies.append(latency_ms)

            if csv_writer is not None:
                csv_writer.writerow({
                    "ImageId": path.name,
                    "height": int(bgr.shape[0]),
                    "width": int(bgr.shape[1]),
                    "safe_background_ratio": f"{safe_ratio:.9f}",
                    "candidate_ratio": f"{candidate_ratio:.9f}",
                    "background_confidence_mean": f"{float(np.asarray(maps['background_confidence']).mean()):.9f}",
                    "base_background_confidence_mean": f"{float(np.asarray(maps['base_background_confidence']).mean()):.9f}",
                    "foreground_probability_mean": f"{float(np.asarray(maps['foreground_probability']).mean()):.9f}",
                    "prototype_similarity_mean": f"{float(np.asarray(maps['prototype_similarity']).mean()):.9f}",
                    "memory_similarity_mean": f"{float(np.asarray(maps['memory_similarity']).mean()):.9f}",
                    "complexity": f"{float(maps['complexity']):.9f}",
                    "retrieval_used": int(retrieval_used),
                    "latency_ms": f"{latency_ms:.6f}",
                    "candidate_pixel_count": int(candidate_pixel_count),
                    "label_png": str(output_path),
                    "real_png": str(real_output_path),
                    "data_txt": str(data_output_path),
                })

            last_progress = print_live_progress(
                progress_label,
                image_index,
                len(images),
                progress_started,
                last_progress,
                interval_sec=progress_interval_sec,
                extra=(
                    f"当前={path.name} | latency={latency_ms:.2f}ms | "
                    f"safe={100.0 * safe_ratio:.2f}% | "
                    f"candidate={100.0 * candidate_ratio:.2f}%"
                ),
            )
    finally:
        if csv_stream is not None:
            csv_stream.close()

    result = {
        "images": len(images),
        "ground_truth_used": False,
        "ground_truth_metrics_computed": False,
        "threshold": BACKGROUND_THRESHOLD,
        "latency_mean_ms": statistics.mean(latencies),
        "latency_median_ms": statistics.median(latencies),
        "latency_p95_ms": float(np.percentile(latencies, 95)),
        "safe_background_ratio_mean": safe_ratio_sum / max(1, len(images)),
        "candidate_ratio_mean": candidate_ratio_sum / max(1, len(images)),
        "retrieval_ratio": retrieval_count / max(1, len(images)),
        "label_output": str(output_dir),
        "real_output": str(real_output_dir),
        "data_output": str(data_output_dir),
        "roi_debug_output": None if roi_output_dir is None else str(roi_output_dir),
        "summary_csv": None if summary_csv_path is None else str(summary_csv_path),
        "data_points": data_points,
        "roi": {
            "raw_component_count": int(raw_component_count),
            "tiny_components_removed": int(tiny_component_removed_count),
            "final_roi_count": int(final_roi_count),
            "average_base_roi_area": base_roi_area_sum / max(1, final_roi_count),
            "average_final_roi_area": final_roi_area_sum / max(1, final_roi_count),
            "mean_area_expansion_ratio": (
                statistics.mean(area_expansion_ratios)
                if area_expansion_ratios else 1.0
            ),
            "max_area_expansion_ratio": max(area_expansion_ratios, default=1.0),
            "confidence_statistic": frozen_postprocess.confidence_statistic,
            "confidence_expansion_threshold": (
                frozen_postprocess.confidence_expansion_threshold
            ),
            "beta": frozen_postprocess.confidence_expansion_beta,
            "postprocess_latency_mean_ms": (
                statistics.mean(postprocess_latencies)
                if postprocess_latencies else 0.0
            ),
            "postprocess_latency_p95_ms": (
                float(np.percentile(postprocess_latencies, 95))
                if postprocess_latencies else 0.0
            ),
        },
    }
    roi_summary = result["roi"]
    print(
        f"[{progress_label}完成] images={result['images']:,} | "
        f"latency={result['latency_mean_ms']:.3f}ms | "
        f"safe={100.0 * result['safe_background_ratio_mean']:.2f}% | "
        f"ROI={roi_summary['final_roi_count']:,} | "
        f"max_expand={roi_summary['max_area_expansion_ratio']:.4f}x | "
        f"post={roi_summary['postprocess_latency_mean_ms']:.3f}ms",
        flush=True,
    )
    return result


def evaluate_deployment(
    model_path: Path,
    csv_path: Path,
    split_dir: Path,
    split_name: str,
    report_path: Path,
    device_name: str,
    no_amp: bool,
    max_images: int = 0,
    progress_interval_sec: float = 5.0,
    loss_patch_size: int = 384,
) -> dict:
    """GT evaluation is validation-only; hidden test is never evaluated here."""
    if split_name != "val":
        raise ValueError(
            "隐藏 test 不允许进入 GT evaluate_deployment；"
            "请使用冻结模型的 label-free run_inference_directory。"
        )
    require_torch()
    require_cv2()
    device = resolve_device(device_name)
    configure_runtime(device)
    channels_last = device.type == "cuda" and os.name != "nt"
    (
        model, model_config, data_config, decision, prototypes, memory, checkpoint
    ) = load_deployment_checkpoint(model_path, device, channels_last)
    gt = ForegroundGTIndex(csv_path, data_config)
    split = build_split_index(split_name, split_dir)
    verify_csv_coverage(gt, [split])
    amp_dtype = choose_amp_dtype(device, not no_amp)
    postprocess_payload = checkpoint.get("postprocess_config")
    frozen_postprocess = (
        None if postprocess_payload is None
        else PostProcessConfig(**postprocess_payload)
    )
    if frozen_postprocess is not None:
        frozen_postprocess.validate()
    metrics = exact_evaluate(
        model,
        split,
        gt,
        device,
        prototypes,
        memory,
        model_config,
        decision,
        amp_dtype,
        channels_last,
        max_images=max_images,
        progress_label=f"{split_name.upper()}评估",
        progress_interval_sec=progress_interval_sec,
        loss_patch_size=loss_patch_size,
        postprocess_config=frozen_postprocess,
        background_prior_config=(
            BackgroundPriorConfig(**checkpoint.get("background_prior_config", {}))
            if checkpoint.get("background_prior_config") is not None
            else BackgroundPriorConfig()
        ),
    )
    metrics.update({
        "model": str(model_path),
        "model_size_mb": model_path.stat().st_size / 1024 ** 2,
        "threshold_source": f"fixed_background_threshold_{BACKGROUND_THRESHOLD:.2f}",
        "decision_config": asdict(decision),
        "prototype_count": 0 if prototypes is None else int(prototypes.vectors.shape[0]),
        "memory_count": 0 if memory is None else int(memory.vectors.shape[0]),
        "postprocess_config": (
            None if frozen_postprocess is None else asdict(frozen_postprocess)
        ),
    })
    write_json_report(report_path, metrics)
    print_evaluation_summary(f"{split_name.upper()}评估完成", metrics)
    print(f"[评估报告] {report_path.resolve()}", flush=True)
    return metrics


def run_ablation(
    model_path: Path,
    csv_path: Path,
    val_dir: Path,
    output_path: Path,
    device_name: str,
    no_amp: bool,
    max_images: int,
) -> dict:
    """Inference-side A/B/C/D ablation on validation only.

    The original ``background_filter.py`` remains the separately runnable
    Baseline. A-D here isolate the incremental evidence of the final model.
    """
    require_torch()
    require_cv2()
    device = resolve_device(device_name)
    configure_runtime(device)
    channels_last = device.type == "cuda" and os.name != "nt"
    model, model_config, data_config, decision, prototypes, memory, _ = (
        load_deployment_checkpoint(model_path, device, channels_last)
    )
    gt = ForegroundGTIndex(csv_path, data_config)
    val_split = build_split_index("val", val_dir)
    verify_csv_coverage(gt, [val_split])
    amp_dtype = choose_amp_dtype(device, not no_amp)
    variants: dict[str, tuple[DecisionConfig, PrototypeState | None]] = {}
    # A: GT-supervised prototypes, without memory and without a veto.
    a = DecisionConfig(**asdict(decision))
    a.foreground_veto_threshold = 1.0
    a.uncertainty_margin = 0.0
    variants["A_gt_background_prototypes"] = (a, None)
    # B: add the foreground protection head.
    variants["B_plus_foreground_protection"] = (
        DecisionConfig(**asdict(decision)), None
    )
    # C: add memory, always queried (fixed compute).
    c = DecisionConfig(**asdict(decision))
    c.complexity_threshold = 0.0
    variants["C_plus_background_memory"] = (c, memory)
    # D: adaptive retrieval fast/slow path.
    variants["D_plus_adaptive_retrieval"] = (
        DecisionConfig(**asdict(decision)), memory
    )
    result = {
        name: exact_evaluate(
            model, val_split, gt, device, prototypes, variant_memory,
            model_config, variant_decision, amp_dtype, channels_last,
            max_images=max_images,
        )
        for name, (variant_decision, variant_memory) in variants.items()
    }
    write_json_report(output_path, result)
    compact_variants = " | ".join(
        f"{name}:FG={_metric_percent(metrics, 'foreground_preservation_recall')},"
        f"BG={_metric_percent(metrics, 'background_removal_rate')}"
        for name, metrics in result.items()
    )
    print(f"[Ablation] {compact_variants}", flush=True)
    print(f"[Ablation报告] {output_path.resolve()}", flush=True)
    return result


def _add_common_data_arguments(parser) -> None:
    parser.add_argument(
        "--train-gt-json", default=str(DEFAULT_GT_JSON),
        help="train 的 COCO instances JSON（bbox [x,y,w,h] 像素坐标）",
    )
    parser.add_argument(
        "--val-gt-json", default=str(DEFAULT_VAL_GT_JSON),
        help="val 的 COCO instances JSON",
    )
    parser.add_argument("--allow-missing-gt", action="store_true")
    parser.add_argument("--no-content-hash-leak-check", action="store_true")


def data_config_from_args(args) -> DataConfig:
    return DataConfig(
        strict_csv_coverage=not args.allow_missing_gt,
        verify_content_leakage=not args.no_content_hash_leak_check,
        margin_image_ratio=getattr(args, "margin_image_ratio", 0.0025),
        margin_patch_ratio=getattr(args, "margin_patch_ratio", 0.004),
        margin_min_pixels=getattr(args, "margin_min_pixels", 2),
        margin_max_pixels=getattr(args, "margin_max_pixels", 16),
    )


def run_logic_tests() -> dict:
    """Fast data-free acceptance tests for the fixed decision and ROI logic."""
    started = time.perf_counter()
    c0 = 0.60
    beta = 4.0

    # Tests 1--4: dead zone, monotonicity and exact mathematical cap.
    low_scale, _ = confidence_to_area_scale(c0, c0, beta)
    assert low_scale == 1.0
    confidence_grid = np.linspace(0.0, 1.0, 1001)
    scales = [confidence_to_area_scale(c, c0, beta)[0] for c in confidence_grid]
    assert all(right + 1.0e-15 >= left for left, right in zip(scales, scales[1:]))
    assert max(scales) <= MAX_ROI_AREA_SCALE + 1.0e-12
    assert math.isclose(scales[-1], MAX_ROI_AREA_SCALE, rel_tol=0.0, abs_tol=1.0e-12)
    robust_values = np.asarray([0.2] * 19 + [1.0], dtype=np.float32)
    assert _component_confidence(robust_values, "trimmed_mean", 0.10) < c0

    config = PostProcessConfig(
        min_candidate_area=3,
        confidence_statistic="trimmed_mean",
        confidence_expansion_threshold=c0,
        confidence_expansion_beta=beta,
    )
    candidate = np.zeros((24, 32), dtype=bool)
    candidate[0, 0] = True  # High-confidence tiny noise must be deleted first.
    candidate[5:9, 7:12] = True
    confidence = np.zeros(candidate.shape, dtype=np.float32)
    confidence[0, 0] = 1.0
    confidence[5:9, 7:12] = 0.97
    post = postprocess_candidate_mask(candidate, confidence, config)

    # Tests 5--7: bounds, pre-expansion tiny filtering, full rectangles.
    assert post["raw_component_count"] == 2
    assert post["tiny_component_removed_count"] == 1
    assert post["final_roi_count"] == 1
    assert not bool(post["final_candidate_mask"][0, 0])
    for roi in post["rois"]:
        assert 0 <= roi["final_x"] < candidate.shape[1]
        assert 0 <= roi["final_y"] < candidate.shape[0]
        assert roi["final_x"] + roi["final_width"] <= candidate.shape[1]
        assert roi["final_y"] + roi["final_height"] <= candidate.shape[0]
        rectangle = post["final_candidate_mask"][
            roi["final_y"]:roi["final_y"] + roi["final_height"],
            roi["final_x"]:roi["final_x"] + roi["final_width"],
        ]
        assert bool(rectangle.all())
        assert roi["final_area"] <= roi["base_area"] * MAX_ROI_AREA_SCALE + 1.0e-12

    # Test 8: validation calibration cannot change the fixed 0.76 threshold.
    rows = [{
        "truth_foreground": np.asarray([True, False]),
        "foreground_probability": np.asarray([0.9, 0.01]),
        "base": np.asarray([0.1, 0.95]),
        "complexity": 0.0,
        "memory_available": False,
        "memory_similarity": np.asarray([0.0, 0.0]),
        "prototype_similarity": np.asarray([0.8, 0.2]),
    }]
    calibrated, calibration = calibrate_decision_from_rows(
        rows, DecisionConfig(), temperature=0.08
    )
    assert calibrated.background_threshold == BACKGROUND_THRESHOLD
    assert calibration["background_threshold_search"] == "removed"
    try:
        DecisionConfig(background_threshold=0.79)
    except ValueError:
        pass
    else:
        raise AssertionError(f"DecisionConfig accepted a non-{BACKGROUND_THRESHOLD:.2f} background threshold")
    immutable_decision = DecisionConfig()
    try:
        immutable_decision.background_threshold = 0.81
    except ValueError:
        pass
    else:
        raise AssertionError("background_threshold mutation was not rejected")
    defaults = TrainConfig()
    assert defaults.epochs == DEFAULT_EPOCHS == 6
    assert defaults.batch_size == FIXED_IMAGE_BATCH_SIZE

    # Test 9: feasibility is a hard gate; BG removal ranks feasible epochs.
    # 边界记录由 MIN_FOREGROUND_RECALL 动态构造(该常量是过滤强度主阀门, 用户会
    # 自行调整): epoch2 恰好可行且 BG 去除最高, epoch3 恰好不可行, 任何取值下
    # 断言都成立。
    recall = MIN_FOREGROUND_RECALL
    records = [
        {"epoch": 1, "val": {
            "foreground_preservation_recall": min(1.0, recall + 0.02),
            "background_removal_rate": 0.35,
            "hard_foreground_recall": 0.99,
            "loss": 0.3,
        }},
        {"epoch": 2, "val": {
            "foreground_preservation_recall": min(1.0, recall + 0.0015),
            "background_removal_rate": 0.68,
            "hard_foreground_recall": 0.98,
            "loss": 0.4,
        }},
        {"epoch": 3, "val": {
            "foreground_preservation_recall": max(0.0, recall - 0.001),
            "background_removal_rate": 0.90,
            "hard_foreground_recall": 0.97,
            "loss": 0.2,
        }},
    ]
    selection = select_best_checkpoint_record(records, DecisionConfig())
    assert selection["best"] is not None
    assert int(selection["best"]["epoch"]) == 2
    no_feasible = select_best_checkpoint_record([records[2]], DecisionConfig())
    assert no_feasible["best"] is None
    assert no_feasible["fallback"] is records[2]

    # Lightweight synthetic post-processing benchmark (no model inference).
    rng = np.random.default_rng(RANDOM_SEED)
    benchmark_mask = np.zeros((256, 256), dtype=bool)
    benchmark_confidence = rng.random((256, 256), dtype=np.float32)
    for _ in range(24):
        x = int(rng.integers(0, 224))
        y = int(rng.integers(0, 224))
        w = int(rng.integers(12, 33))
        h = int(rng.integers(12, 33))
        benchmark_mask[y:y + h, x:x + w] = True
    benchmark_confidence[benchmark_mask] = 0.97
    benchmark_latencies = []
    benchmark_post = None
    for _ in range(30):
        iteration_started = time.perf_counter()
        benchmark_post = postprocess_candidate_mask(
            benchmark_mask, benchmark_confidence, config
        )
        benchmark_latencies.append(
            1000.0 * (time.perf_counter() - iteration_started)
        )
    assert benchmark_post is not None
    assert benchmark_post["max_area_expansion_ratio"] <= MAX_ROI_AREA_SCALE + 1.0e-12
    return {
        "status": "passed",
        "tests_passed": 9,
        "background_threshold": calibrated.background_threshold,
        "min_foreground_recall": calibrated.min_foreground_recall,
        "selected_synthetic_best_epoch": int(selection["best"]["epoch"]),
        "synthetic_roi": {
            "raw_component_count": benchmark_post["raw_component_count"],
            "tiny_components_removed": benchmark_post["tiny_component_removed_count"],
            "final_roi_count": benchmark_post["final_roi_count"],
            "average_base_roi_area": benchmark_post["average_base_roi_area"],
            "average_final_roi_area": benchmark_post["average_final_roi_area"],
            "mean_area_expansion_ratio": benchmark_post[
                "mean_area_expansion_ratio"
            ],
            "max_area_expansion_ratio": benchmark_post[
                "max_area_expansion_ratio"
            ],
            "confidence_expansion_threshold": c0,
            "beta": beta,
            "postprocess_latency_mean_ms": statistics.mean(benchmark_latencies),
            "postprocess_latency_p95_ms": float(
                np.percentile(benchmark_latencies, 95)
            ),
        },
        "elapsed_ms": 1000.0 * (time.perf_counter() - started),
    }


def build_parser() -> argparse.ArgumentParser:
    """One-click training parser: there are no user-facing run modes."""
    parser = argparse.ArgumentParser(
        description=(
            f"一键训练安全背景模型：固定背景阈值{BACKGROUND_THRESHOLD:.2f}，Val按FG recall>={100.0 * MIN_FOREGROUND_RECALL:.1f}%后最大BG removal选best；"
            "Test无GT、无验证，只用冻结best模型推理并单独输出。"
        )
    )
    _add_common_data_arguments(parser)
    parser.add_argument("--train", default=str(DEFAULT_TRAIN_DIR))
    parser.add_argument("--val", default=str(DEFAULT_VAL_DIR))
    parser.add_argument("--test", default=str(DEFAULT_TEST_DIR))
    parser.add_argument("--model-out", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument(
        "--training-metrics-csv", default="",
        help="默认保存为 <model_stem>_training_metrics.csv；每个完成的 epoch 一行",
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--real-output-dir", default=str(DEFAULT_REAL_OUTPUT_DIR))
    parser.add_argument("--data-output-dir", default=str(DEFAULT_DATA_OUTPUT_DIR))
    parser.add_argument("--output-csv", default=str(DEFAULT_OUTPUT_CSV))
    parser.add_argument("--test-output-dir", default=str(DEFAULT_TEST_OUTPUT_DIR))
    parser.add_argument("--test-real-output-dir", default=str(DEFAULT_TEST_REAL_OUTPUT_DIR))
    parser.add_argument("--test-data-output-dir", default=str(DEFAULT_TEST_DATA_OUTPUT_DIR))
    parser.add_argument("--test-output-csv", default=str(DEFAULT_TEST_OUTPUT_CSV))
    parser.add_argument("--roi-output-dir", default=str(DEFAULT_ROI_OUTPUT_DIR))
    parser.add_argument("--test-roi-output-dir", default=str(DEFAULT_TEST_ROI_OUTPUT_DIR))
    parser.add_argument(
        "--logic-tests-only", action="store_true",
        help="只运行内置阈值、选模与 ROI 逻辑测试，不读取训练数据",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        choices=(DEFAULT_EPOCHS,),
        default=DEFAULT_EPOCHS,
        help=f"固定为 {DEFAULT_EPOCHS}",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=FIXED_IMAGE_BATCH_SIZE,
        help=(
            f"每步加载的图片数（image batch），默认 {FIXED_IMAGE_BATCH_SIZE}。"
            "显存不足（CUDA OOM）时调小，显存充裕可调大提速；"
            "effective patch batch = batch × patches_per_image。"
        ),
    )
    parser.add_argument("--patch-size", type=int, default=384)
    parser.add_argument("--patches-per-image", type=int, default=2)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--embedding-dim", type=int, default=16)
    parser.add_argument("--k-train", type=int, default=128)
    parser.add_argument("--k-infer", type=int, default=96)
    parser.add_argument("--memory-size", type=int, default=24)
    parser.add_argument("--prototype-update-every", type=int, default=2)
    parser.add_argument(
        "--prototype-ema-momentum", type=float, default=0.90,
        help="fresh KMeans 与上一套 prototype 对齐后的 EMA momentum；仅训练阶段",
    )
    parser.add_argument("--prototype-samples", type=int, default=200_000)
    parser.add_argument("--kmeans-iterations", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=-1, help="-1=自动")
    parser.add_argument("--prefetch-factor", type=int, default=3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-channels-last", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-images", type=int, default=0)
    parser.add_argument("--max-test-images", type=int, default=0)
    parser.add_argument(
        "--no-roi-debug", action="store_true",
        help="不写 AS（roi）_* 调试输出(下游检测器不用, 省时间省空间)",
    )
    parser.add_argument(
        "--calibration-max-images", type=int, default=0,
        help="ROI 校准只使用前 N 张 Val 图(0=全部 1547 张)。4K 下全量校准约需数小时; "
             "想加速可设 300~500(会牺牲少量校准精度, 属于参考实现已有的 "
             "PostProcessConfig.calibration_max_images 参数)",
    )
    parser.add_argument(
        "--diagnostic-val-images", type=int, default=0,
        help="FixedPrototype/PrototypeSwap 诊断使用的 Val 图片数；默认0关闭以提高训练效率",
    )
    parser.add_argument("--gradient-diagnostics", action="store_true",
                        help="可选：开启首 batch 多任务梯度诊断（默认关闭）")
    parser.add_argument("--gradient-diagnostic-every", type=int, default=1)
    parser.add_argument(
        "--progress-interval", type=float, default=5.0,
        help="实时进度打印间隔（秒）",
    )
    parser.add_argument("--margin-image-ratio", type=float, default=0.0025)
    parser.add_argument("--margin-patch-ratio", type=float, default=0.004)
    parser.add_argument("--margin-min-pixels", type=int, default=2)
    parser.add_argument("--margin-max-pixels", type=int, default=16)
    parser.add_argument(
        "--near-zero-safe-background-ratio", type=float, default=0.01,
        help="仅用于诊断 failure case；不会强制删除像素。默认 safe_background<=1%% 记为 near-zero",
    )
    parser.add_argument(
        "--small-target-quantile", type=float, default=0.25,
        help="按 GT 正样本 foreground_area_ratio 的分位数定义 small-target subset；默认 P25",
    )
    parser.add_argument(
        "--background-prior-failure-examples", type=int, default=20,
        help="报告中最多保留多少个 near-zero failure case 明细",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=DEFAULT_EPOCHS,
        help="连续多少个 epoch 未改善才早停；默认6，确保默认6-epoch计划不会提前结束",
    )
    return parser


def verify_one_click_inputs(
    gt_json_paths,
    train_dir: Path,
    val_dir: Path,
    test_dir: Path,
    data_config: DataConfig,
) -> tuple[dict, tuple[Path, ...]]:
    """Validate train/val GT coverage and split isolation. Test is label-free.

    The hidden test split is deliberately NOT required to appear in the GT JSON.
    It is only checked for image-level/content leakage against train/val.
    """
    data_config.validate()
    gt = ForegroundGTIndex(gt_json_paths, data_config)
    train_split = build_split_index("train", train_dir)
    val_split = build_split_index("val", val_dir)
    test_split = build_split_index("test", test_dir)
    splits = [train_split, val_split, test_split]
    assert_disjoint_splits(
        splits, verify_content=data_config.verify_content_leakage
    )
    # Only train/val are supervised. Hidden test labels are intentionally absent.
    verify_csv_coverage(gt, [train_split, val_split])
    missing_test = sum(
        1 for path in test_split.images if not gt.contains(path.name)
    )
    inspection = gt.inspect()
    summary = {
        "gt_json": [str(Path(p)) for p in gt.json_paths],
        "gt_annotation_rows": inspection.row_count,
        "gt_unique_images": inspection.unique_image_ids,
        "gt_annotated_images": inspection.annotated_image_ids,
        "gt_empty_annotation_images": inspection.empty_annotation_rows,
        "gt_multi_box_images": inspection.multi_rle_image_ids,
        "train_images": len(train_split.images),
        "val_images": len(val_split.images),
        "test_images": len(test_split.images),
        "train_val_gt_coverage": "required_and_passed",
        "test_gt_coverage": "not_required",
        "test_images_absent_from_gt": int(missing_test),
        "test_ground_truth_used": False,
        "split_leakage": "passed",
    }
    # Reuse these exact, already-verified train/val paths when the checkpoint
    # Bloom filter reports a possible Test overlap.  No GT data is included.
    training_reference_paths = tuple(train_split.images) + tuple(val_split.images)
    return summary, training_reference_paths


def next_test_report_path(path: Path) -> Path:
    """Never overwrite a previous final-test report."""
    if not path.exists():
        return path
    stamp = time.strftime("%Y%m%d_%H%M%S")
    candidate = path.with_name(f"{path.stem}_{stamp}{path.suffix}")
    counter = 2
    while candidate.exists():
        candidate = path.with_name(
            f"{path.stem}_{stamp}_{counter}{path.suffix}"
        )
        counter += 1
    return candidate


def _reset_generated_outputs(
    directories: Sequence[Path],
    csv_paths: Sequence[Path],
    protected_roots: Sequence[Path],
) -> None:
    """Create clean generated-output locations without ever touching input roots."""
    protected = [root.resolve() for root in protected_roots]
    for path in directories:
        resolved = path.resolve()
        for root in protected:
            if resolved == root or root in resolved.parents or resolved in root.parents:
                raise ValueError(
                    f"输出目录与输入数据目录存在包含关系，拒绝清理: output={path}, input={root}"
                )
        if path.exists():
            if not path.is_dir():
                raise ValueError(f"期望输出目录但发现普通文件: {path}")
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)
    for csv_path in csv_paths:
        resolved = csv_path.resolve()
        for root in protected:
            if resolved == root or root in resolved.parents:
                raise ValueError(
                    f"输出CSV位于输入数据目录内，拒绝覆盖: {csv_path}"
                )
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        if csv_path.exists():
            if csv_path.is_dir():
                raise ValueError(f"期望CSV文件但发现目录: {csv_path}")
            csv_path.unlink()


def run_one_click_pipeline(args) -> dict:
    """Train/Val with GT, then frozen best-model inference on hidden unlabeled test."""
    logic_test_report = run_logic_tests()
    if args.logic_tests_only:
        synthetic_roi = logic_test_report["synthetic_roi"]
        print(
            f"[逻辑测试] status={logic_test_report['status']} | "
            f"tests={logic_test_report['tests_passed']} | "
            f"threshold={logic_test_report['background_threshold']:.2f} | "
            f"FG约束={100.0 * logic_test_report['min_foreground_recall']:.1f}% | "
            f"max_expand={synthetic_roi['max_area_expansion_ratio']:.4f}x | "
            f"elapsed={logic_test_report['elapsed_ms']:.2f}ms",
            flush=True,
        )
        return logic_test_report
    gt_json_paths = [
        Path(args.train_gt_json),
        Path(args.val_gt_json),
    ]
    # SeaDroneSee 数据集已自带 train/val/test 划分（Compressed Version/images/{split}），
    # 不再调用 prepare_target_only_split 做 7:2:1 切分；--train/--val/--test
    # 默认已指向数据集的三个图片目录，显式传入时仍以传入参数为准。
    train_dir = Path(args.train)
    val_dir = Path(args.val)
    test_dir = Path(args.test)
    model_out = Path(args.model_out)
    output_dir = Path(args.output_dir)
    real_output_dir = Path(args.real_output_dir)
    data_output_dir = Path(args.data_output_dir)
    output_csv = Path(args.output_csv)
    test_output_dir = Path(args.test_output_dir)
    test_real_output_dir = Path(args.test_real_output_dir)
    test_data_output_dir = Path(args.test_data_output_dir)
    test_output_csv = Path(args.test_output_csv)
    roi_output_dir = None if args.no_roi_debug else Path(args.roi_output_dir)
    test_roi_output_dir = None if args.no_roi_debug else Path(args.test_roi_output_dir)
    training_metrics_csv = (
        Path(args.training_metrics_csv)
        if str(args.training_metrics_csv).strip()
        else model_out.with_name(f"{model_out.stem}_training_metrics.csv")
    )

    data_config = data_config_from_args(args)
    # One-click contract: train/val are always fully supervised by the GT CSV.
    # Test is the only split allowed to be absent from the CSV.
    data_config.strict_csv_coverage = True
    model_config = ModelConfig(
        width=args.width,
        embedding_dim=args.embedding_dim,
        k_train=args.k_train,
        k_infer_max=args.k_infer,
        memory_max=args.memory_size,
        prototype_update_every=args.prototype_update_every,
        prototype_ema_momentum=args.prototype_ema_momentum,
        prototype_samples=args.prototype_samples,
        kmeans_iterations=args.kmeans_iterations,
    )
    decision = DecisionConfig(
        background_threshold=BACKGROUND_THRESHOLD,
        min_foreground_recall=MIN_FOREGROUND_RECALL,
    )
    train_config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        patch_size=args.patch_size,
        patches_per_image=args.patches_per_image,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        amp=not args.no_amp,
        channels_last=not args.no_channels_last,
        resume=not args.no_resume,
        max_train_batches=args.max_train_batches,
        max_val_images=args.max_val_images,
        progress_interval_sec=max(1.0, args.progress_interval),
        early_stopping_patience=max(0, args.early_stopping_patience),
        gradient_diagnostics=bool(args.gradient_diagnostics),
        gradient_diagnostic_every=max(1, args.gradient_diagnostic_every),
        diagnostic_val_images=max(0, args.diagnostic_val_images),
    )
    background_prior_config = BackgroundPriorConfig(
        enabled=True,
        near_zero_safe_background_ratio=max(
            0.0, min(1.0, args.near_zero_safe_background_ratio)
        ),
        small_target_quantile=max(
            1.0e-6, min(1.0, args.small_target_quantile)
        ),
        max_failure_examples=max(0, args.background_prior_failure_examples),
    )
    background_prior_config.validate()
    postprocess_config = PostProcessConfig(
        visualization_dir=str(
            RESULTS2_ROOT / "checkpoint等文件" / "artifacts" / "postprocess_visualizations"
        ),
        calibration_max_images=max(0, int(args.calibration_max_images)),
    )

    print(
        f"\n[一键流程] build={SCRIPT_BUILD}\n"
        "[1/4] 检查 train/val GT JSON 覆盖及 train/val/test 数据隔离；"
        "test 不要求出现在 GT...",
        flush=True,
    )
    input_summary, training_reference_paths = verify_one_click_inputs(
        gt_json_paths, train_dir, val_dir, test_dir, data_config
    )
    print(
        f"[输入检查] train={int(input_summary.get('train_images', 0)):,} | "
        f"val={int(input_summary.get('val_images', 0)):,} | "
        f"test={int(input_summary.get('test_images', 0)):,} | "
        f"GT标注={int(input_summary.get('gt_annotation_rows', 0)):,} | "
        "coverage=passed | leakage=passed",
        flush=True,
    )

    print(
        f"\n[2/4] 开始训练；固定 threshold={BACKGROUND_THRESHOLD:.2f}，"
        f"Val 按 FG recall>={100.0 * MIN_FOREGROUND_RECALL:.1f}% 后最大化 BG removal 选择 best...",
        flush=True,
    )
    training_result = train_pipeline(
        gt_json_paths,
        train_dir,
        val_dir,
        model_out,
        data_config,
        model_config,
        decision,
        train_config,
        postprocess_config,
        background_prior_config,
        args.device,
        deterministic=args.deterministic,
        training_metrics_csv_path=training_metrics_csv,
    )

    epochs_trained = int(training_result.get("epochs_trained_this_run", 1))
    generated_dirs = [
        output_dir, real_output_dir, data_output_dir,
        test_output_dir, test_real_output_dir, test_data_output_dir,
    ]
    if roi_output_dir is not None:
        generated_dirs.append(roi_output_dir)
    if test_roi_output_dir is not None:
        generated_dirs.append(test_roi_output_dir)
    if epochs_trained > 0:
        _reset_generated_outputs(
            generated_dirs,
            [output_csv, test_output_csv],
            [train_dir, val_dir, test_dir],
        )
    else:
        print(
            "[3/4 前置] 本次训练阶段没有产生新 epoch(纯续跑), "
            "保留已有推理输出, 推理阶段跳过已完成的图片...",
            flush=True,
        )

    print(
        "\n[3/4] Best模型已冻结。将 Val 的最终预测写入 "
        "AS / AS（real） / AS（data）及独立CSV...",
        flush=True,
    )
    val_output_result = run_inference_directory(
        model_out,
        val_dir,
        output_dir,
        real_output_dir,
        data_output_dir,
        args.device,
        args.no_amp,
        train_config.progress_interval_sec,
        roi_output_dir=roi_output_dir,
        summary_csv_path=output_csv,
        progress_label="VAL最终输出",
        enforce_training_leakage_guard=False,
        resume_existing=(epochs_trained == 0),
    )

    print(
        "\n[4/4] 隐藏 Test 只使用冻结 best 模型做无标签推理；"
        "不读取GT、不计算FG/BG正确率、不参与任何选模或校准。\n"
        "      输出到 AS_test / AS（real）_test / AS（data）_test / AS_test.csv...",
        flush=True,
    )
    test_output_result = run_inference_directory(
        model_out,
        test_dir,
        test_output_dir,
        test_real_output_dir,
        test_data_output_dir,
        args.device,
        args.no_amp,
        train_config.progress_interval_sec,
        roi_output_dir=test_roi_output_dir,
        summary_csv_path=test_output_csv,
        progress_label="TEST无标签输出",
        enforce_training_leakage_guard=True,
        max_images=args.max_test_images,
        training_reference_paths=training_reference_paths,
        resume_existing=(epochs_trained == 0),
    )

    training_history = training_result.get("training", {}).get("history", [])
    train_last_loss = (
        training_history[-1].get("loss") if training_history else None
    )
    val_metrics = training_result.get("validation", {})
    training_summary = training_result.get("training", {})
    best_metrics = training_summary.get("best_validation_metrics", {})
    best_fg_recall = best_metrics.get("foreground_preservation_recall")
    loss_summary = {
        "train_last_epoch_loss": train_last_loss,
        "val_frozen_model_loss": val_metrics.get("loss"),
        "test_loss": None,
        "test_loss_reason": "hidden_test_has_no_gt_and_is_not_evaluated",
    }
    final_result = {
        "status": "completed",
        "model": str(model_out),
        "model_size_mb": training_result["model_mb"],
        "selection_policy": {
            "background_threshold": BACKGROUND_THRESHOLD,
            "hard_constraint": "foreground_preservation_recall>=0.98",
            "objective": "maximize_background_removal_rate",
            "selection_split": "val_only",
        },
        "best_model": {
            "best_epoch": training_summary.get("best_epoch"),
            "foreground_preservation_recall": best_fg_recall,
            "foreground_to_background_error": (
                None if best_fg_recall is None else 1.0 - float(best_fg_recall)
            ),
            "background_removal_rate": best_metrics.get(
                "background_removal_rate"
            ),
            "constraint_satisfied": bool(
                best_fg_recall is not None
                and float(best_fg_recall) >= MIN_FOREGROUND_RECALL
            ),
            "highest_background_removal_among_feasible": True,
        },
        "validation_metrics": val_metrics,
        "validation_roi_metrics": val_metrics.get("postprocess_metrics"),
        "training_metrics_csv": str(training_metrics_csv),
        "training_metrics_columns": list(TRAINING_METRICS_FIELDS),
        "logic_tests": logic_test_report,
        "loss_summary": loss_summary,
        "test_policy": {
            "ground_truth_required": False,
            "ground_truth_read": False,
            "ground_truth_metrics_computed": False,
            "used_for_model_selection": False,
            "used_for_calibration": False,
            "purpose": "frozen_best_model_inference_only",
        },
        "validation_outputs": {
            "label_png": str(output_dir),
            "real_png": str(real_output_dir),
            "txt": str(data_output_dir),
            "csv": str(output_csv),
            "roi_debug": None if roi_output_dir is None else str(roi_output_dir),
            "images": val_output_result["images"],
            "roi_summary": val_output_result["roi"],
        },
        "test_outputs": {
            "label_png": str(test_output_dir),
            "real_png": str(test_real_output_dir),
            "txt": str(test_data_output_dir),
            "csv": str(test_output_csv),
            "roi_debug": None if test_roi_output_dir is None else str(test_roi_output_dir),
            "images": test_output_result["images"],
            "label_free_summary": test_output_result,
        },
    }
    final_report_path = model_out.with_name(
        f"{model_out.stem}_final_report.json"
    )
    final_result["final_report"] = str(final_report_path.resolve())
    write_json_report(final_report_path, final_result)
    best_summary = final_result["best_model"]
    val_roi_summary = val_output_result["roi"]
    print(
        "\n================ 流程完成 ================",
        flush=True,
    )
    print(
        f"[BestModel] epoch={best_summary['best_epoch']} | "
        f"FG保留={_metric_percent(best_summary, 'foreground_preservation_recall')} | "
        f"FG误删={_metric_percent(best_summary, 'foreground_to_background_error')} | "
        f"BG去除={_metric_percent(best_summary, 'background_removal_rate')}",
        flush=True,
    )
    print(
        f"[VAL ROI] raw={val_roi_summary['raw_component_count']:,} | "
        f"tiny_removed={val_roi_summary['tiny_components_removed']:,} | "
        f"final={val_roi_summary['final_roi_count']:,} | "
        f"mean_expand={val_roi_summary['mean_area_expansion_ratio']:.4f}x | "
        f"max_expand={val_roi_summary['max_area_expansion_ratio']:.4f}x | "
        f"post={val_roi_summary['postprocess_latency_mean_ms']:.3f}ms",
        flush=True,
    )
    print(
        f"[输出] model={model_out.resolve()} | "
        f"training_csv={training_metrics_csv.resolve()} | "
        f"report={final_report_path.resolve()}",
        flush=True,
    )
    return final_result


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(
        list(sys.argv[1:] if argv is None else argv)
    )
    run_one_click_pipeline(args)


if __name__ == "__main__":
    main()