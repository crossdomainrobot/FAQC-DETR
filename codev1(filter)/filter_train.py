# -*- coding: utf-8 -*-
"""使用已训练好的 SafeBackground 模型(safe_background.pt)对训练集做背景过滤。

SeaDroneSee 适配版：复用 826_off.py 的冻结模型推理流程，与生成 val/test 输出
完全一致。输出写到 D:\\Seadronesee\\背景过滤\\输出 下与 val/test 同名的 train 目录：

    AS（label）_train   —— label 调色板 PNG（前景黑 / 背景蓝 / 记忆黄）
    AS（real）_train    —— 背景填 [67,54,123]、前景保留原图（检测器唯一输入，JPG）
    AS（data）_train    —— 网格降采样 margin TXT（体积可控、检测器不用）
    AS（roi）_train     —— ROI 调试 PNG + JSON（检测器不用）
    AS_train.csv        —— 推理 manifest

用法:
    python filter_train.py                    # 全部 train，只写 label + real(检测器所需，快)
    python filter_train.py --full             # 完整输出(额外写 data TXT + ROI 调试)
    python filter_train.py --max-images 20    # 极小规模测试(只跑前 20 张)

说明:
    默认(不带参数)走 real-only：复用 826_off 中完全相同的 infer_image / postprocess /
    输出函数，只写 label + real，跳过逐像素 data TXT 与 ROI 调试文件的写出；
    real/label 与完整模式逐字节一致。data TXT 对检测器训练无影响。带断点续跑：
    已存在的 real 文件会跳过。
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODULE_PATH = HERE / "826_off.py"

RESULTS2_ROOT = HERE / "输出"
DEFAULT_MODEL = RESULTS2_ROOT / "checkpoint等文件" / "safe_background.pt"
DEFAULT_TRAIN_DIR = Path(r"D:\Seadronesee\Compressed Version\images\train")


def _load_826_module():
    """以独立名称加载 826_off.py。

    ``826_off`` 以数字开头，不能作为合法模块名直接 ``import``；必须用
    importlib 从文件路径加载。这里与 build_coco_dataset.py / generate_train_data_txt.py
    采用同一套加载方式，避免 dataclasses(KW_ONLY) 因模块未注册而报错。
    """
    if not MODULE_PATH.is_file():
        raise FileNotFoundError(f"826_off.py 不存在: {MODULE_PATH}")
    spec = importlib.util.spec_from_file_location("s826_background_filter", MODULE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法创建 826_off.py 的导入规格: {MODULE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run_full(m, args):
    """完整输出（label/real/data/roi/csv），直接复用 run_inference_directory。"""
    return m.run_inference_directory(
        model_path=Path(args.model),
        input_path=Path(args.train),
        output_dir=RESULTS2_ROOT / "AS（label）_train",
        real_output_dir=RESULTS2_ROOT / "AS（real）_train",
        data_output_dir=RESULTS2_ROOT / "AS（data）_train",
        device_name=args.device,
        no_amp=args.no_amp,
        roi_output_dir=RESULTS2_ROOT / "AS（roi）_train",
        summary_csv_path=RESULTS2_ROOT / "AS_train.csv",
        progress_label="TRAIN过滤",
        enforce_training_leakage_guard=False,
        max_images=args.max_images,
    )


def run_real_only(m, args):
    """只写 label + real PNG（检测器所需），跳过逐像素 data TXT 与 ROI 调试。

    逐张处理逻辑与 826_off.run_inference_directory 完全一致，只是不写
    data TXT / ROI。带断点续跑：已存在且尺寸正确的 real PNG 会跳过。
    """
    m.require_torch()
    m.require_cv2()
    device = m.resolve_device(args.device)
    m.configure_runtime(device)
    channels_last = device.type == "cuda" and __import__("os").name != "nt"

    model, model_config, _data_config, decision, prototypes, memory, checkpoint = (
        m.load_deployment_checkpoint(Path(args.model), device, channels_last)
    )
    postprocess_payload = checkpoint.get("postprocess_config")
    if postprocess_payload is None:
        raise ValueError("checkpoint 缺少已校准的 confidence-adaptive ROI 配置")
    frozen_postprocess = m.PostProcessConfig(**postprocess_payload)
    frozen_postprocess.validate()
    if not frozen_postprocess.is_frozen():
        raise ValueError("checkpoint 中的 ROI 配置尚未完成 Val 校准")
    amp_dtype = m.choose_amp_dtype(device, not args.no_amp)

    split = m.build_split_index("train", Path(args.train))
    images = list(split.images)
    if args.max_images > 0:
        images = images[: int(args.max_images)]
    if not images:
        raise RuntimeError(f"没有推理图片: {args.train}")

    output_dir = RESULTS2_ROOT / "AS（label）_train"
    real_output_dir = RESULTS2_ROOT / "AS（real）_train"
    output_dir.mkdir(parents=True, exist_ok=True)
    real_output_dir.mkdir(parents=True, exist_ok=True)

    total = len(images)
    done = skipped = failed = 0
    safe_sum = 0.0
    started = time.perf_counter()
    last_progress = started
    for index, path in enumerate(images, start=1):
        stem = path.stem
        label_target = output_dir / f"{stem}.png"
        real_target = real_output_dir / f"{stem}{m.REAL_OUTPUT_SUFFIX}"
        if real_target.is_file():
            # 断点续跑：已存在的 real 输出视为完成（尺寸会在正常写流程中被保证）。
            skipped += 1
            last_progress = _progress(m, "TRAIN过滤(real-only)", index, total,
                                      started, last_progress, args.progress_interval,
                                      f"{stem} 跳过")
            continue
        try:
            bgr = m.imread_unicode(path)
            maps, _latency = m.infer_image(
                model, bgr, device, prototypes, memory, model_config,
                decision, amp_dtype, channels_last,
            )
            raw_label_map = m.build_output_label_map(maps, decision)
            raw_candidate = raw_label_map < 0
            post = m.postprocess_candidate_mask(
                raw_candidate,
                np.asarray(maps["foreground_probability"], dtype=np.float32),
                frozen_postprocess,
            )
            final_candidate = np.asarray(post["final_candidate_mask"], dtype=bool)
            label_map = raw_label_map.copy()
            label_map[raw_candidate & ~final_candidate] = 0
            label_map[final_candidate] = -1

            m.imwrite_unicode(label_target, m.labels_to_output_image(label_map))
            m.imwrite_unicode(real_target, m.labels_to_real_output(bgr, label_map))
            safe_sum += float((~final_candidate).mean())
            done += 1
        except Exception as exc:  # noqa: BLE001 —— 坏图只跳过，不中断整批
            failed += 1
            print(f"[real-only] 跳过坏图 {path.name}: {exc}", flush=True)
        last_progress = _progress(m, "TRAIN过滤(real-only)", index, total,
                                  started, last_progress, args.progress_interval,
                                  stem)

    elapsed = time.perf_counter() - started
    print(
        f"[TRAIN过滤(real-only)完成] total={total:,} 写出={done:,} 跳过={skipped:,} "
        f"失败={failed:,} | safe背景占比均值={safe_sum / max(done, 1):.2%} | "
        f"耗时={elapsed / 60.0:.1f}min 平均={total / max(elapsed, 1e-9):.2f}张/s",
        flush=True,
    )
    return {
        "images": total, "written": done, "skipped": skipped, "failed": failed,
        "label_output": str(output_dir), "real_output": str(real_output_dir),
    }


def _progress(m, label, index, total, started, last, interval, name):
    now = time.perf_counter()
    if index != 1 and index < total and now - last < interval:
        return last
    elapsed = max(now - started, 1e-9)
    rate = index / elapsed
    eta = max(0.0, total - index) / max(rate, 1e-9)
    print(
        f"[{label}] {index}/{total} ({100.0 * index / max(total, 1):.1f}%) "
        f"速度={rate:.2f}张/s ETA={eta / 60.0:.1f}min 当前={name}",
        flush=True,
    )
    return now


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="对训练集做背景过滤(复用 826_off 冻结模型推理)"
    )
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--train", default=str(DEFAULT_TRAIN_DIR))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--full", action="store_true",
                        help="完整输出(label/real/data/roi/CSV)；默认只写 label+real")
    parser.add_argument("--max-images", type=int, default=0,
                        help=">0 时只处理前 N 张(极小规模测试用)")
    parser.add_argument("--progress-interval", type=float, default=5.0)
    args = parser.parse_args(argv)

    m = _load_826_module()
    if args.full:
        result = run_full(m, args)
    else:
        result = run_real_only(m, args)
    print("\n[train过滤] 完成:", result, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
