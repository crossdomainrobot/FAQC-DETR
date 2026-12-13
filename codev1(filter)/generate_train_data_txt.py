from __future__ import annotations

"""为 train 全部图片生成 AS（data）_train 的 margin TXT。

SeaDroneSee 适配版：复用 826_off.py 中与在线推理完全相同的流程
（infer_image -> 标签 -> ROI 后处理 -> TXT），只写出网格降采样 margin 数据 TXT，
不重复写 label / real（real 已存在）。TXT 由 write_output_txt(grid_max_side=...) 在
降采样网格上写出并带棋盘格采样，随后的 subsample_text 保持幂等。带断点续跑
（原子写 + 扫描已完成的 .txt）。
"""

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from subsample_half import subsample_text

DEFAULT_MODEL = Path(
    r"D:\Seadronesee\背景过滤\输出\checkpoint等文件\safe_background.pt"
)
DEFAULT_INPUT_DIR = Path(
    r"D:\Seadronesee\Compressed Version\images\train"
)
DEFAULT_DATA_OUTPUT_DIR = Path(
    r"D:\Seadronesee\背景过滤\输出\AS（data）_train"
)

MODULE_PATH = Path(__file__).resolve().parent / "826_off.py"


def load_module():
    spec = importlib.util.spec_from_file_location("s826_background", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses(KW_ONLY) 需要模块已注册
    spec.loader.exec_module(module)
    return module


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="生成 train 的 AS（data） margin TXT")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--data-output-dir", default=str(DEFAULT_DATA_OUTPUT_DIR))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--max-images", type=int, default=0, help="0=全部；否则仅处理前 N 张（用于烟测）")
    parser.add_argument("--progress-interval", type=float, default=10.0)
    parser.add_argument("--manifest", default="")
    parser.add_argument("--shard", type=int, default=None, help="shard index 0..num_shards-1")
    parser.add_argument("--num-shards", type=int, default=1, help="number of parallel shards")
    args = parser.parse_args(argv)

    m = load_module()
    m.require_torch()
    m.require_cv2()

    device = m.resolve_device(args.device)
    m.configure_runtime(device)
    channels_last = device.type == "cuda"

    model, model_config, _data_config, decision, prototypes, memory, checkpoint = (
        m.load_deployment_checkpoint(Path(args.model), device, channels_last)
    )
    postprocess_payload = checkpoint.get("postprocess_config")
    if postprocess_payload is None:
        raise ValueError("checkpoint 缺少已校准的 ROI 配置，拒绝输出")
    frozen_postprocess = m.PostProcessConfig(**postprocess_payload)
    frozen_postprocess.validate()
    if not frozen_postprocess.is_frozen():
        raise ValueError("checkpoint 中的 ROI 配置尚未冻结")
    amp_dtype = m.choose_amp_dtype(device, not args.no_amp)
    prototype_count = 0 if prototypes is None else int(prototypes.vectors.shape[0])

    split = m.build_split_index("train", Path(args.input_dir))
    images = list(split.images)
    if args.shard is not None and args.num_shards > 1:
        images = images[args.shard::args.num_shards]
    if args.max_images > 0:
        images = images[: int(args.max_images)]
    if not images:
        raise RuntimeError("没有需要处理的图片")

    data_out = Path(args.data_output_dir)
    data_out.mkdir(parents=True, exist_ok=True)

    # 清理上次可能遗留的 .tmp 临时文件
    for stale in data_out.glob(".*.txt.tmp"):
        try:
            stale.unlink()
        except OSError:
            pass

    # 断点续跑：扫描已完成的 .txt
    done = {path.stem for path in data_out.glob("*.txt")}
    if done:
        print(f"[resume] 已存在 {len(done):,} 个 txt，将跳过", flush=True)

    print(
        f"[启动] model={Path(args.model).resolve()}\n"
        f"       input={Path(args.input_dir).resolve()} (images={len(images):,})\n"
        f"       data_output={data_out.resolve()}\n"
        f"       background_k={prototype_count} | device={device} | "
        f"amp={'off' if amp_dtype is None else str(amp_dtype).split('.')[-1]}",
        flush=True,
    )

    started = time.perf_counter()
    last_progress = started
    total_points = 0
    processed = 0
    failed: list[tuple[str, str]] = []

    for index, path in enumerate(images, start=1):
        stem = path.stem
        final_path = data_out / f"{stem}.txt"
        if stem in done:
            continue
        try:
            bgr = m.imread_unicode(path)
            maps, latency = m.infer_image(
                model, bgr, device, prototypes, memory,
                model_config, decision, amp_dtype, channels_last,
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
            # 与 run_inference_directory 完全一致：极小候选像素归背景，
            # 保留像素归属于完整 ROI。
            label_map[raw_candidate & ~final_candidate] = 0
            label_map[final_candidate] = -1

            tmp_path = data_out / f".{stem}.txt.tmp"
            count = m.write_output_txt(
                tmp_path, path, label_map, maps, decision, prototype_count,
                grid_max_side=m.TXT_GRID_MAX_SIDE, checkerboard=True,
            )
            tmp_path.write_text(
                subsample_text(tmp_path.read_text(encoding="utf-8")),
                encoding="utf-8",
                newline="\n",
            )
            os.replace(tmp_path, final_path)
            total_points += count
            processed += 1
        except Exception as exc:  # 单图失败不中断整批
            failed.append((stem, repr(exc)))
            print(f"[跳过] {stem}: {exc}", flush=True)

        last_progress = m.print_live_progress(
            "TRAIN数据输出",
            index,
            len(images),
            started,
            last_progress,
            interval_sec=args.progress_interval,
            extra=(
                f"当前={path.name} | latency={1000.0 * latency:.2f}ms | "
                f"黑像素累计={total_points:,}"
            ),
        )

    elapsed = time.perf_counter() - started
    summary = {
        "model": str(Path(args.model).resolve()),
        "input_dir": str(Path(args.input_dir).resolve()),
        "data_output_dir": str(data_out.resolve()),
        "images_total": len(images),
        "processed_this_run": processed,
        "already_done": len(done),
        "failed": len(failed),
        "failed_images": failed,
        "total_data_points": int(total_points),
        "elapsed_sec": round(elapsed, 3),
        "background_k": int(prototype_count),
    }
    manifest = Path(args.manifest) if args.manifest else data_out.with_name(
        f"{data_out.name}_manifest.json"
    )
    manifest.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"\n[完成] 总图片={len(images):,} | 本次处理={processed:,} | "
        f"跳过(已存在)={len(done):,} | 失败={len(failed):,} | "
        f"黑像素累计={total_points:,} | 耗时={elapsed:.1f}s",
        flush=True,
    )
    print(f"[manifest] {manifest.resolve()}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
