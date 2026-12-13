# -*- coding: utf-8 -*-
"""评估背景过滤的「漏检」: 有多少 GT 目标被误判成背景(被删除)。

对比 GT 标注(COCO bbox)与重新生成的过滤输出 AS（real）_{split}/*.jpg:
  - AS（real）里背景被填成 BGR [67,54,123], 前景保留原图;
  - 对每个 GT bbox: 看「中心点是否被保留(前景)」以及「框内前景保留比例」。

用法(解释器 D:/Seadronesee/OWT/.venv/Scripts/python.exe):
  python eval_missed.py --split val          # val 有 GT(默认)
  python eval_missed.py --split train        # train 也有 GT
  python eval_missed.py --split val --max-images 300   # 只看前 N 张(快)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import cv2

OUT = Path(r"D:\Seadronesee\背景过滤\输出")
ANN_DIR = Path(r"D:\Seadronesee\Compressed Version\annotations")
FILL = np.array([67, 54, 123], dtype=np.int32)   # BGR 填充色
TOL = 30                                          # JPEG 压缩容差


def imread_unicode(p):
    d = np.fromfile(p, dtype=np.uint8)
    return cv2.imdecode(d, cv2.IMREAD_COLOR) if d.size else None


def load_boxes(split):
    ann_path = ANN_DIR / f"instances_{split}.json"
    if not ann_path.is_file():
        print(f"[eval] 找不到 GT 标注: {ann_path}", file=sys.stderr)
        return None
    ann = json.load(open(ann_path, encoding="utf-8"))
    id2name = {im["id"]: im["file_name"] for im in ann["images"]}
    boxes = {}
    for a in ann["annotations"]:
        if a.get("category_id", 0) >= 1:
            boxes.setdefault(id2name[a["image_id"]], []).append(a["bbox"])  # x,y,w,h
    return boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--max-images", type=int, default=0)
    args = ap.parse_args()

    boxes = load_boxes(args.split)
    if boxes is None:
        return 1

    real_dir = OUT / f"AS（real）_{args.split}"
    jpgs = sorted(real_dir.glob("*.jpg"))
    if args.max_images > 0:
        jpgs = jpgs[: args.max_images]

    total = center_kept = any_kept = 0
    kept_fracs = []
    for i, jpg in enumerate(jpgs, 1):
        bb = boxes.get(jpg.name, [])
        if not bb:
            continue
        img = imread_unicode(jpg)
        if img is None:
            continue
        h, w = img.shape[:2]
        kept = (np.abs(img.astype(np.int32) - FILL).sum(axis=-1) > TOL)
        for (x, y, bw, bh) in bb:
            x0, y0 = int(x), int(y)
            x1, y1 = min(int(x + bw), w), min(int(y + bh), h)
            if x1 <= x0 or y1 <= y0:
                continue
            total += 1
            frac = float(kept[y0:y1, x0:x1].mean())
            kept_fracs.append(frac)
            cx = min(int(x + bw / 2), w - 1)
            cy = min(int(y + bh / 2), h - 1)
            center_kept += bool(kept[cy, cx])
            any_kept += bool(frac > 0)
        if i % 200 == 0:
            print(f"[eval] {i}/{len(jpgs)} ...", flush=True)

    if total == 0:
        print("[eval] 没有评估到任何 GT 框", flush=True)
        return 1
    kf = np.array(kept_fracs)
    print("\n========== 背景过滤漏检评估(%s) ==========" % args.split)
    print(f"评估图片数: {len(jpgs)} | GT 目标框总数: {total}")
    print(f"框中心点被保留(召回):     {center_kept}/{total} = {center_kept / total:.2%}")
    print(f"框内至少 1 前景像素(宽松): {any_kept}/{total} = {any_kept / total:.2%}")
    print(f"框中心点被误删(误删率):   {total - center_kept}/{total} = {(total - center_kept) / total:.2%}")
    print(f"框内前景保留比例: 均值 {kf.mean():.2%} | 中位数 {np.median(kf):.2%}")
    print(f"  完全漏删(框内 0 前景):    {(kf == 0).sum()} 个 ({(kf == 0).mean():.2%})")
    print(f"  少量保留(0 < frac < 50%): {int(((kf > 0) & (kf < 0.5)).sum())} 个")
    print(f"  大部分保留(frac >= 50%):  {int((kf >= 0.5).sum())} 个 ({(kf >= 0.5).mean():.2%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
