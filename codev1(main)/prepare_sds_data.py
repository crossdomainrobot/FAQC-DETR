# -*- coding: utf-8 -*-
"""为 SeaDroneSee 构建 datasets/sds:COCO JSON -> YOLO txt 标签 + 图片硬链接。

在 PyCharm 里直接 Run(Shift+F10)即可, 无需传参。

数据源(只读, 绝不修改):
    D:\\Seadronesee\\Compressed Version\\annotations\\instances_train.json
    D:\\Seadronesee\\Compressed Version\\annotations\\instances_val.json
    D:\\Seadronesee\\Compressed Version\\images\\{train,val,test}\\*.jpg

输出(本目录 datasets/sds, 每次重建前会清空该目录):
    datasets/sds/images/{split}/{stem}.jpg   —— 原图硬链接(不复制, 不占额外磁盘)
    datasets/sds/labels/{train,val}/{stem}.txt —— `cls cx cy w h`(0-1 归一化)
    datasets/sds/manifest.json

类别映射: SeaDroneSee 的 category_id 1..5 -> YOLO cls 0..4:
    1=swimmer -> 0, 2=boat -> 1, 3=jetski -> 2, 4=life_saving_appliances -> 3, 5=buoy -> 4
    category 0 ("ignored") 在数据集中无任何标注, 直接丢弃。
test 官方无标注(纯推理集), 只硬链接图片, 不生成 labels。

注意: 本项目(软置信度先验管线)的训练输入是「原图 + 软置信度 mask」,
mask 由 prepare_conf_prior.py 从背景过滤模块输出生成, 与本脚本无关。
"""
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = Path(r'D:\Seadronesee\Compressed Version')
ANN_DIR = DATASET_ROOT / 'annotations'
IMG_DIR = DATASET_ROOT / 'images'
OUT = PROJECT_ROOT / 'datasets' / 'sds'
DATASET_VERSION = 'seadronesee-coco-v1'

SPLITS_WITH_GT = ('train', 'val')
ALL_SPLITS = ('train', 'val', 'test')
# COCO category_id -> YOLO cls
CAT_MAP = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
CLASS_NAMES = ['swimmer', 'boat', 'jetski', 'life_saving_appliances', 'buoy']


def _hardlink(src: Path, dst: Path) -> None:
    """硬链接优先, 文件系统不允许时回退复制(跨卷/权限异常)。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def convert_coco_json(json_path: Path, labels_dir: Path) -> dict:
    """把一个 COCO instances JSON 转成 labels_dir 下的 YOLO txt, 返回统计。"""
    labels_dir.mkdir(parents=True, exist_ok=True)
    with json_path.open('r', encoding='utf-8') as f:
        payload = json.load(f)

    anns_by_image: dict[int, list] = {}
    for ann in payload.get('annotations', []):
        anns_by_image.setdefault(int(ann['image_id']), []).append(ann)

    written = skipped_cat = total_boxes = 0
    for image_entry in payload.get('images', []):
        image_id = int(image_entry['id'])
        file_name = image_entry.get('file_name', '')
        stem = Path(file_name).stem if file_name else str(image_id)
        width = int(image_entry['width'])
        height = int(image_entry['height'])
        lines = []
        for ann in anns_by_image.get(image_id, []):
            cat = int(ann['category_id'])
            if cat not in CAT_MAP:
                skipped_cat += 1  # category 0 (ignored) 无标注, 防御性跳过
                continue
            x, y, w, h = (float(v) for v in ann['bbox'])
            cx = (x + w / 2.0) / width
            cy = (y + h / 2.0) / height
            nw = w / width
            nh = h / height
            # 防御性截断(数据集已校验合法, 这里防浮点边界)
            cx, cy, nw, nh = (max(0.0, min(1.0, v)) for v in (cx, cy, nw, nh))
            if nw <= 0 or nh <= 0:
                continue
            lines.append(f'{CAT_MAP[cat]} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}')
            total_boxes += 1
        (labels_dir / f'{stem}.txt').write_text(
            '\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8'
        )
        written += 1
    return {'images': written, 'boxes': total_boxes, 'skipped_unknown_cat': skipped_cat}


def link_images(split: str) -> int:
    """把 Compressed Version 的图片硬链接进 datasets/sds/images/{split}, 返回张数。"""
    src_dir = IMG_DIR / split
    dst_dir = OUT / 'images' / split
    dst_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for src in sorted(src_dir.glob('*')):
        if src.is_file() and src.suffix.casefold() in {'.jpg', '.jpeg', '.png'}:
            _hardlink(src, dst_dir / src.name)
            count += 1
    return count


def build() -> dict:
    """(重新)构建 datasets/sds, 返回统计。"""
    started = time.time()
    if OUT.exists():
        shutil.rmtree(OUT)  # 只清本项目自己的 datasets/sds, 绝不触碰数据源
    (OUT / 'images').mkdir(parents=True, exist_ok=True)
    (OUT / 'labels').mkdir(parents=True, exist_ok=True)

    stats: dict = {}
    for split in SPLITS_WITH_GT:
        json_path = ANN_DIR / f'instances_{split}.json'
        if not json_path.is_file():
            raise FileNotFoundError(f'缺少标注 JSON: {json_path}')
        stats[split] = convert_coco_json(json_path, OUT / 'labels' / split)
        print(f'[prepare_sds] {split}: 标签 {stats[split]["images"]} 张 / '
              f'{stats[split]["boxes"]} 框', flush=True)

    for split in ALL_SPLITS:
        n = link_images(split)
        stats.setdefault(split, {})['images_linked'] = n
        print(f'[prepare_sds] {split}: 图片硬链接 {n} 张', flush=True)

    manifest = {
        'dataset_version': DATASET_VERSION,
        'built_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'source': str(DATASET_ROOT),
        'annotations': {
            split: str(ANN_DIR / f'instances_{split}.json')
            for split in SPLITS_WITH_GT
        },
        'category_map': {str(k): v for k, v in CAT_MAP.items()},
        'names': CLASS_NAMES,
        'nc': len(CLASS_NAMES),
        'splits': stats,
    }
    manifest_path = OUT / 'manifest.json'
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    elapsed = time.time() - started
    print(f'[prepare_sds] 构建完成, 用时 {elapsed:.1f}s -> {OUT}', flush=True)
    return manifest


def ensure_sds_data() -> dict:
    """数据集缺失或版本变化时自动重建; 已就绪则跳过(供训练入口调用)。"""
    manifest_path = OUT / 'manifest.json'
    need = True
    if manifest_path.exists():
        try:
            m = json.loads(manifest_path.read_text(encoding='utf-8'))
            need = (m.get('dataset_version') != DATASET_VERSION)
        except Exception:
            need = True
    if need:
        print('[prepare_sds] 数据集缺失或版本变化, 开始构建 datasets/sds ...', flush=True)
        return build()
    print('[prepare_sds] datasets/sds 已就绪, 跳过构建', flush=True)
    return json.loads(manifest_path.read_text(encoding='utf-8'))


if __name__ == '__main__':
    build()
