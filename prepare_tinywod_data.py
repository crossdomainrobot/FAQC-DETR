# -*- coding: utf-8 -*-
"""Prepare the TinyWOD dataset view under ``datasets/tinywod``.

Input (read-only, YOLO format):
    <TINYWOD_ROOT>/images/{train,val,test}/*.jpg
    <TINYWOD_ROOT>/labels/{train,val,test}/*.txt

Output:
    datasets/tinywod/images/{split}/*      hard links (or copies)
    datasets/tinywod/labels/{split}/*.txt  YOLO labels (single class: target)
    datasets/tinywod/manifest.json

Set ``TINYWOD_ROOT`` to override the default source directory
``<project>/data/TinyWOD``.
"""
import json
import os
import shutil
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = Path(os.getenv('TINYWOD_ROOT', str(PROJECT_ROOT / 'data' / 'TinyWOD')))
OUT = PROJECT_ROOT / 'datasets' / 'tinywod'
DATASET_VERSION = 'tinywod-yolo-v1'
SPLITS = ('train', 'val', 'test')
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
CLASS_NAMES = ['target']


def _hardlink(src: Path, dst: Path) -> None:
    """Hard-link src to dst, falling back to a copy across volumes."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def link_split(split: str) -> dict:
    """Link images and labels for one split; return counts."""
    src_img = DATASET_ROOT / 'images' / split
    src_lbl = DATASET_ROOT / 'labels' / split
    if not src_img.is_dir():
        raise FileNotFoundError(f'image directory not found: {src_img}')
    if not src_lbl.is_dir():
        raise FileNotFoundError(f'label directory not found: {src_lbl}')

    dst_img = OUT / 'images' / split
    dst_lbl = OUT / 'labels' / split
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    images = 0
    for src in sorted(src_img.glob('*')):
        if src.is_file() and src.suffix.lower() in IMAGE_SUFFIXES:
            _hardlink(src, dst_img / src.name)
            images += 1

    labels = 0
    for src in sorted(src_lbl.glob('*.txt')):
        if src.is_file():
            _hardlink(src, dst_lbl / src.name)
            labels += 1

    missing_labels = sum(
        1 for p in dst_img.glob('*')
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES and not (dst_lbl / f'{p.stem}.txt').is_file()
    )
    return {'images': images, 'labels': labels, 'missing_labels': missing_labels}


def build() -> dict:
    """Rebuild datasets/tinywod and return dataset statistics."""
    started = time.time()
    if not DATASET_ROOT.is_dir():
        raise FileNotFoundError(f'TinyWOD source directory not found: {DATASET_ROOT}')
    if OUT.exists():
        shutil.rmtree(OUT)

    stats = {}
    for split in SPLITS:
        stats[split] = link_split(split)
        print(f'[prepare_tinywod] {split}: {stats[split]["images"]} images / '
              f'{stats[split]["labels"]} labels', flush=True)

    manifest = {
        'dataset_version': DATASET_VERSION,
        'built_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'source': str(DATASET_ROOT),
        'names': CLASS_NAMES,
        'nc': len(CLASS_NAMES),
        'splits': stats,
    }
    manifest_path = OUT / 'manifest.json'
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    elapsed = time.time() - started
    print(f'[prepare_tinywod] built in {elapsed:.1f}s -> {OUT}', flush=True)
    return manifest


def ensure_tinywod_data() -> dict:
    """Build datasets/tinywod when missing or outdated; otherwise reuse it."""
    manifest_path = OUT / 'manifest.json'
    need = True
    if manifest_path.exists():
        try:
            m = json.loads(manifest_path.read_text(encoding='utf-8'))
            need = (m.get('dataset_version') != DATASET_VERSION)
        except Exception:
            need = True
    if need:
        print('[prepare_tinywod] building datasets/tinywod ...', flush=True)
        return build()
    print('[prepare_tinywod] datasets/tinywod is ready', flush=True)
    return json.loads(manifest_path.read_text(encoding='utf-8'))


if __name__ == '__main__':
    build()
