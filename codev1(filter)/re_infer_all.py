# -*- coding: utf-8 -*-
"""用「修改后的判定(前景头主导)」重跑背景过滤推理, 重新生成 AS（label）/AS（real）/AS（data）。

背景过滤模型 safe_background.pt 本身没改(只改了 826_off.py 里 infer_tensor 的
safe_background 判定: 删掉了 background_confidence>=阈值 那条门槛), 因此**不需要重新训练**。
本脚本只做冻结模型推理, 跳过训练与 ROI 校准, 直接复用 checkpoint 里已冻结的
postprocess 配置, 重新输出 train/val/test 三份过滤结果。

用法(在 PyCharm 中 Run 本文件, 解释器 D:/Seadronesee/OWT/.venv/Scripts/python.exe):
  1. 先删除旧输出(否则新旧混淆), 要删:
       D:\\Seadronesee\\背景过滤\\输出\\ 下的
       AS（real）_train / AS（real）_val / AS（real）_test
       AS（data）_train / AS（data）_val / AS（data）_test
       AS（label）_train / AS（label）_val / AS（label）_test
       AS_train.csv / AS_val.csv / AS_test.csv
  2. Run 本文件。

可选参数:
  --max-images N   每个 split 只跑前 N 张(烟测用)
  --device cuda/auto
  --no-amp         关闭混合精度
"""
import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULE_PATH = HERE / "826_off.py"
OUT = HERE / "输出"
MODEL = OUT / "checkpoint等文件" / "safe_background.pt"
IMG_ROOT = Path(r"D:\Seadronesee\Compressed Version\images")


def _load_826():
    spec = importlib.util.spec_from_file_location("s826_reinfer", MODULE_PATH)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description="重跑背景过滤推理(新判定, 免重训)")
    ap.add_argument("--max-images", type=int, default=0,
                    help=">0 时每个 split 只处理前 N 张(烟测)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args(argv)

    m = _load_826()
    splits = {
        "train": (IMG_ROOT / "train", OUT / "AS_train.csv"),
        "val": (IMG_ROOT / "val", OUT / "AS_val.csv"),
        "test": (IMG_ROOT / "test", OUT / "AS_test.csv"),
    }
    for split, (img_dir, csv_path) in splits.items():
        if not img_dir.is_dir():
            print(f"[re_infer] 跳过 {split}: 目录不存在 {img_dir}", flush=True)
            continue
        print(f"\n===== 重跑 {split} 推理(新判定) =====", flush=True)
        result = m.run_inference_directory(
            model_path=MODEL,
            input_path=img_dir,
            output_dir=OUT / f"AS（label）_{split}",
            real_output_dir=OUT / f"AS（real）_{split}",
            data_output_dir=OUT / f"AS（data）_{split}",
            device_name=args.device,
            no_amp=args.no_amp,
            roi_output_dir=None,           # 跳过 roi 调试输出(下游不用, 省时省盘)
            summary_csv_path=csv_path,
            progress_label=f"{split}过滤",
            enforce_training_leakage_guard=False,
            max_images=args.max_images,
        )
        print(f"[re_infer] {split} 完成: {result}", flush=True)

    print("\n[re_infer] 全部完成。", flush=True)
    print("下一步: 跑 mymethodcomparison/prepare_conf_prior.py 重新生成先验 mask, "
          "然后重训两个检测器(mymethodcomparison/run_new.py、OWT/train_owrt.py)。",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
