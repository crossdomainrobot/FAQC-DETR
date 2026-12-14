# -*- coding: utf-8 -*-
r"""Build the OWRT dataset from original Airbus RGB images and front-end results.

Input:
  - original images: ``<OWRT_ORIGINAL_IMAGES>/{train,val,test}``
  - filtered images: ``<OWRT_RESULTS2_ROOT>/AS（real）_{train,val,test}``
  - ground truth:    ``<OWRT_GT_CSV>`` (Airbus ``train_ship_segmentations_v2.csv``)

Output (``datasets/owrt`` by default):
  images/{train,val,test}  filtered images used as detector input
  masks/{train,val,test}   continuous occupancy priors derived from filtered images
  labels/{train,val,test}  YOLO boxes built from the official Airbus RLE annotations
  manifest.json

Environment variables:
  OWRT_ORIGINAL_IMAGES, OWRT_RESULTS2_ROOT, OWRT_GT_CSV, OWRT_DATASET_OUT,
  OWRT_MASK_COLOR_TOLERANCE
"""
import csv
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / 'data'
RESULTS2_ROOT = Path(os.getenv('OWRT_RESULTS2_ROOT', str(DATA_ROOT / 'airbus_filtered')))
ORIGINAL_SPLIT_ROOT = Path(os.getenv('OWRT_ORIGINAL_IMAGES', str(DATA_ROOT / 'airbus_original_split')))
GT_CSV = Path(os.getenv('OWRT_GT_CSV', str(DATA_ROOT / 'train_ship_segmentations_v2.csv')))
OUT = Path(os.getenv('OWRT_DATASET_OUT', str(PROJECT_ROOT / 'datasets/owrt')))
SPLITS = ('train', 'val', 'test')
FILL_BGR = np.array([67, 54, 123], dtype=np.uint8)
FILL_TOLERANCE = int(os.getenv('OWRT_MASK_COLOR_TOLERANCE', '8'))
if not 0 <= FILL_TOLERANCE <= 255:
    raise ValueError(f'OWRT_MASK_COLOR_TOLERANCE must be in [0,255], got {FILL_TOLERANCE}')
IMG_H = 768
IMG_W = 768
DATASET_VERSION = 'airbus-original-rgb-independent-prior-v7'
PROGRESS_INTERVAL = 5.0
IMAGE_SUFFIXES = {'.bmp', '.dng', '.jpeg', '.jpg', '.mpo', '.png', '.tif', '.tiff', '.webp'}


def original_dir(split: str) -> Path:
    """Original RGB directory for one split."""
    return ORIGINAL_SPLIT_ROOT / split


def filtered_dir(split: str) -> Path:
    """Filtered-image directory for one split."""
    return RESULTS2_ROOT / f'AS（real）_{split}'


def log(msg):
    print(f'[prepare] {msg}', flush=True)


def _rle_runs(rle, width=IMG_W, height=IMG_H):
    """Parse Airbus 1-based ``start length`` pairs into validated 0-based runs."""
    nums = [int(v) for v in str(rle).split()]
    if not nums or len(nums) % 2:
        raise ValueError(f'Invalid Airbus RLE: expected start/length pairs, got {rle!r}')

    total = width * height
    runs = []
    for i in range(0, len(nums), 2):
        start, length = nums[i] - 1, nums[i + 1]
        if start < 0 or length <= 0 or start + length > total:
            raise ValueError(f'Airbus RLE run is outside {height}x{width}: {rle!r}')
        runs.append((start, length))
    return runs


def rle_decode(rle, width=IMG_W, height=IMG_H):
    """Decode an Airbus RLE into a ``(height, width)`` mask.

    Airbus uses transposed expansion order: a flat RLE buffer is shaped as
    ``(width, height)`` and then transposed.
    """
    flat = np.zeros(width * height, dtype=np.uint8)
    for start, length in _rle_runs(rle, width=width, height=height):
        flat[start:start + length] = 1
    return flat.reshape((width, height)).T


def rle_bbox(rle, width=IMG_W, height=IMG_H):
    """Return an Airbus RLE bounding box as ``[x, y, w, h]``."""
    x0, y0, x1, y1 = width, height, -1, -1
    for start, length in _rle_runs(rle, width=width, height=height):
        end = start + length - 1
        run_x0, run_x1 = start // height, end // height
        if run_x0 == run_x1:
            run_y0, run_y1 = start % height, end % height
        else:
            run_y0, run_y1 = 0, height - 1
        x0, x1 = min(x0, run_x0), max(x1, run_x1)
        y0, y1 = min(y0, run_y0), max(y1, run_y1)
    return [x0, y0, x1 - x0 + 1, y1 - y0 + 1]


def read_gt(valid_stems):
    """Read ground truth into ``{stem: [{rle, bbox}, ...]}``."""
    log(f'reading ground truth {GT_CSV.name} ...')
    t0 = time.time()
    gt = {}
    n_ship = 0
    with GT_CSV.open('r', encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if 'ImageId' not in (reader.fieldnames or []) or 'EncodedPixels' not in (reader.fieldnames or []):
            raise ValueError('ground-truth CSV requires ImageId and EncodedPixels columns')
        for row in reader:
            image_id = str(row.get('ImageId', '')).strip()
            rle = (row.get('EncodedPixels') or '').strip()
            if not rle:
                continue
            stem = image_id.rsplit('.', 1)[0]
            if stem not in valid_stems:
                continue
            gt.setdefault(stem, []).append({'rle': rle, 'bbox': rle_bbox(rle)})
            n_ship += 1
    log(f'  {n_ship} ships in {len(gt)} images, {time.time()-t0:.1f}s')
    return gt


def mask_of(img):
    """Convert a filtered image to continuous foreground occupancy in [0, 1]."""
    delta = np.abs(img.astype(np.int16) - FILL_BGR.astype(np.int16).reshape(1, 1, 3))
    dist = delta.mean(axis=2)
    return np.clip(dist / (FILL_TOLERANCE * 3), 0.0, 1.0).astype(np.float32)


def hardlink_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        import shutil
        shutil.copy2(src, dst)


def scan_images(directory):
    """Return one image path per stem; reject duplicate stems."""
    paths = sorted(p for p in directory.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    by_stem = {}
    for path in paths:
        if path.stem in by_stem:
            raise ValueError(f'duplicate image stem: {by_stem[path.stem]} and {path}')
        by_stem[path.stem] = path
    return by_stem


def write_binary_mask(path, mask):
    """Write a single-channel occupancy mask (0-255) using ASCII-safe IO."""
    ok, encoded = cv2.imencode('.png', (np.clip(mask, 0.0, 1.0) * 255).astype(np.uint8))
    if not ok:
        raise OSError(f'cannot encode mask: {path}')
    path.write_bytes(encoded.tobytes())


def build():
    for split in SPLITS:
        if not original_dir(split).exists():
            raise FileNotFoundError(f'original RGB directory not found: {original_dir(split)}')
        if not filtered_dir(split).exists():
            raise FileNotFoundError(f'filtered image directory not found: {filtered_dir(split)}')
    if not GT_CSV.exists():
        raise FileNotFoundError(f'ground-truth CSV not found: {GT_CSV}')

    output_path = OUT.resolve()
    protected_paths = [PROJECT_ROOT.resolve(), ORIGINAL_SPLIT_ROOT.resolve(), RESULTS2_ROOT.resolve(), GT_CSV.resolve()]
    if any(output_path == path or output_path in path.parents for path in protected_paths):
        raise ValueError(f'OWRT_DATASET_OUT cannot be the project or an input-data directory: {OUT}')

    if OUT.exists():
        import shutil
        shutil.rmtree(OUT)
        log(f'removed previous dataset {OUT}')

    log('scanning original and filtered images ...')
    t0 = time.time()
    per_split = {}
    all_paired = set()
    for split in SPLITS:
        original_stems = scan_images(original_dir(split))
        filtered_stems = scan_images(filtered_dir(split))
        paired = set(original_stems).intersection(filtered_stems)
        if not original_stems:
            raise FileNotFoundError(f'no original images in {original_dir(split)}')
        if not filtered_stems:
            raise FileNotFoundError(f'no filtered images in {filtered_dir(split)}')
        if not paired:
            raise ValueError(f'{split}: no common filenames between original and filtered images')
        per_split[split] = (original_stems, filtered_stems)
        all_paired.update(paired)
        missing_original = len(set(filtered_stems).difference(original_stems))
        missing_filtered = len(set(original_stems).difference(filtered_stems))
        log(f'  {split}: paired {len(paired)}; missing original {missing_original}, missing filtered {missing_filtered}')
    log(f'  paired {len(all_paired)} images in {time.time()-t0:.1f}s')

    gt = read_gt(all_paired)
    if not gt:
        raise ValueError('no ground-truth entries match the paired images; check GT_CSV and image directories')

    log(f'building datasets/owrt: {len(all_paired):,} images ...')

    n_keep_total = 0
    mask_pixels = mask_total = 0
    split_counts = {}
    for split in SPLITS:
        original_stems, filtered_stems = per_split[split]
        stems = sorted(set(original_stems).intersection(filtered_stems))
        split_counts[split] = len(stems)
        img_dir = OUT / 'images' / split
        lbl_dir = OUT / 'labels' / split
        mask_dir = OUT / 'masks' / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        last_log = t0
        n_box = 0
        for i, stem in enumerate(stems, 1):
            original = original_stems[stem]
            filtered = filtered_stems[stem]
            original_img = cv2.imdecode(np.fromfile(str(original), dtype=np.uint8), cv2.IMREAD_COLOR)
            filtered_img = cv2.imdecode(np.fromfile(str(filtered), dtype=np.uint8), cv2.IMREAD_COLOR)
            if original_img is None:
                raise FileNotFoundError(f'cannot read original RGB image: {original}')
            if filtered_img is None:
                raise FileNotFoundError(f'cannot read filtered image: {filtered}')
            if original_img.shape[:2] != (IMG_H, IMG_W):
                raise ValueError(f'Airbus image must be {IMG_H}x{IMG_W}, got {original_img.shape[:2]}: {original}')
            if filtered_img.shape[:2] != (IMG_H, IMG_W):
                raise ValueError(f'Airbus filtered image must be {IMG_H}x{IMG_W}, got {filtered_img.shape[:2]}: {filtered}')
            hardlink_or_copy(filtered, img_dir / filtered.name)
            prior = mask_of(filtered_img)
            write_binary_mask(mask_dir / f'{stem}.png', prior)
            mask_pixels += int(prior.sum())
            mask_total += int(prior.size)

            boxes = [instance['bbox'] for instance in gt.get(stem, [])]
            n_keep_total += len(boxes)
            n_box += len(boxes)
            with open(lbl_dir / f'{stem}.txt', 'w', encoding='utf-8') as f:
                for x, y, w, h in boxes:
                    cx, cy = (x + w / 2) / IMG_W, (y + h / 2) / IMG_H
                    f.write(f'0 {cx:.6f} {cy:.6f} {w / IMG_W:.6f} {h / IMG_H:.6f}\n')
            now = time.time()
            if now - last_log >= PROGRESS_INTERVAL or i == len(stems):
                elapsed = now - t0
                rate = i / max(elapsed, 1e-9)
                eta = (len(stems) - i) / max(rate, 1e-9)
                last_log = now
                log(f'  [{split}] {i}/{len(stems)} ({100.0 * i / max(len(stems), 1):.1f}%) '
                    f'{rate:.1f} img/s | {elapsed / 60.0:.1f} min elapsed | '
                    f'{eta / 60.0:.1f} min left | boxes {n_box}')

    log(f'kept all {n_keep_total} instances; mean prior occupancy {mask_pixels / max(mask_total, 1):.2%}')

    manifest = {
        'dataset_version': DATASET_VERSION,
        'built_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'positive_images': len(gt),
        'train_images': split_counts['train'],
        'val_images': split_counts['val'],
        'test_images': split_counts['test'],
        'gt_boxes_kept': n_keep_total,
        'gt_boxes_dropped': 0,
        'mask_occupancy': mask_pixels / max(mask_total, 1),
        'mask_fill_bgr': FILL_BGR.tolist(),
        'mask_color_tolerance': FILL_TOLERANCE,
        'original_images': str(ORIGINAL_SPLIT_ROOT),
        'filtered_images': str(RESULTS2_ROOT / 'AS（real）'),
    }
    with open(OUT / 'manifest.json', 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    log(f'done: {manifest}')
    return manifest


if __name__ == '__main__':
    build()
