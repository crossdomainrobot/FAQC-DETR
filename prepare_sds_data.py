# -*- coding: utf-8 -*-
"""Prepare the SeaDroneSee dataset view under ``datasets/sds``.

Input (read-only):
    <SDS_IMAGE_ROOT>/annotations/instances_{train,val}.json
    <SDS_IMAGE_ROOT>/images/{train,val,test}/*.jpg

Output:
    datasets/sds/images/{split}/{stem}.jpg     hard links (or copies)
    datasets/sds/labels/{train,val}/{stem}.txt YOLO labels ``cls cx cy w h``
    datasets/sds/manifest.json

Category mapping (COCO id -> YOLO class):
    1 swimmer -> 0, 2 boat -> 1, 3 jetski -> 2,
    4 life_saving_appliances -> 3, 5 buoy -> 4.
    Category 0 ("ignored") is discarded. The official test split has no labels
    and gets images only.

Set ``SDS_IMAGE_ROOT`` to override the default source directory
``<project>/data/SeaDroneSee``.
"""
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np  # noqa: F401  (kept for compatibility with downstream imports)

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = Path(os.getenv('SDS_IMAGE_ROOT', str(PROJECT_ROOT / 'data' / 'SeaDroneSee')))
ANN_DIR = DATASET_ROOT / 'annotations'
IMG_DIR = DATASET_ROOT / 'images'
OUT = PROJECT_ROOT / 'datasets' / 'sds'
DATASET_VERSION = 'seadronesee-coco-v1'

SPLITS_WITH_GT = ('train', 'val')
ALL_SPLITS = ('train', 'val', 'test')
CAT_MAP = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
CLASS_NAMES = ['swimmer', 'boat', 'jetski', 'life_saving_appliances', 'buoy']


def _hardlink(src: Path, dst: Path) -> None:
    """Hard-link src to dst, falling back to a copy across volumes."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def convert_coco_json(json_path: Path, labels_dir: Path) -> dict:
    """Convert one COCO instances JSON file to YOLO txt labels."""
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
                skipped_cat += 1
                continue
            x, y, w, h = (float(v) for v in ann['bbox'])
            cx = (x + w / 2.0) / width
            cy = (y + h / 2.0) / height
            nw = w / width
            nh = h / height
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
    """Link images for one split into datasets/sds/images/{split}."""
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
    """Rebuild datasets/sds and return dataset statistics."""
    started = time.time()
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / 'images').mkdir(parents=True, exist_ok=True)
    (OUT / 'labels').mkdir(parents=True, exist_ok=True)

    stats: dict = {}
    for split in SPLITS_WITH_GT:
        json_path = ANN_DIR / f'instances_{split}.json'
        if not json_path.is_file():
            raise FileNotFoundError(f'annotation JSON not found: {json_path}')
        stats[split] = convert_coco_json(json_path, OUT / 'labels' / split)
        print(f'[prepare_sds] {split}: {stats[split]["images"]} label files / '
              f'{stats[split]["boxes"]} boxes', flush=True)

    for split in ALL_SPLITS:
        n = link_images(split)
        stats.setdefault(split, {})['images_linked'] = n
        print(f'[prepare_sds] {split}: linked {n} images', flush=True)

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
    print(f'[prepare_sds] built in {elapsed:.1f}s -> {OUT}', flush=True)
    return manifest


def ensure_sds_data() -> dict:
    """Build datasets/sds when missing or outdated; otherwise reuse it."""
    manifest_path = OUT / 'manifest.json'
    need = True
    if manifest_path.exists():
        try:
            m = json.loads(manifest_path.read_text(encoding='utf-8'))
            need = (m.get('dataset_version') != DATASET_VERSION)
        except Exception:
            need = True
    if need:
        print('[prepare_sds] building datasets/sds ...', flush=True)
        return build()
    print('[prepare_sds] datasets/sds is ready', flush=True)
    return json.loads(manifest_path.read_text(encoding='utf-8'))


if __name__ == '__main__':
    build()
