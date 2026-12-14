# -*- coding: utf-8 -*-
"""Pre-training audit of dataset integrity and foreground-prior coverage.

This script does not train a model. It checks three things before launching an
expensive experiment:
1. The foreground-prior model and the baseline use the same train/val images
   and labels.
2. Every image has a readable, up-to-date paired prior mask.
3. The geometric coverage of the prior over all ground-truth boxes, especially
   COCO-small boxes.

Examples:
  python audit_focus_prior.py --focus-yaml sds_data_exp_recal.yaml --strict
  python audit_focus_prior.py --focus-yaml sds_data_exp_recal.yaml \
      --owt-yaml path/to/baseline_data.yaml --strict
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import yaml
from PIL import Image

IMAGE_SUFFIXES = {'.bmp', '.jpeg', '.jpg', '.png', '.tif', '.tiff', '.webp'}


def _resolve_existing(path_value, yaml_dir: Path, fallback_root: Optional[Path] = None) -> Path:
    path = Path(str(path_value)).expanduser()
    if path.is_absolute():
        return path
    candidates = [yaml_dir / path, Path.cwd() / path]
    if fallback_root is not None:
        candidates.insert(0, fallback_root / path)
    return next((p.resolve() for p in candidates if p.exists()), candidates[0].resolve())


def load_data_yaml(path) -> tuple[Path, dict, Path]:
    yaml_path = Path(path).expanduser().resolve()
    if not yaml_path.is_file():
        raise FileNotFoundError(f'data YAML not found: {yaml_path}')
    data = yaml.safe_load(yaml_path.read_text(encoding='utf-8')) or {}
    root_value = data.get('path', '.')
    root = _resolve_existing(root_value, yaml_path.parent)
    return yaml_path, data, root


def _expand_image_entry(entry, root: Path, yaml_dir: Path) -> list[Path]:
    if isinstance(entry, (list, tuple)):
        result = []
        for item in entry:
            result.extend(_expand_image_entry(item, root, yaml_dir))
        return result
    path = _resolve_existing(entry, yaml_dir, fallback_root=root)
    if path.is_dir():
        return sorted(p.resolve() for p in path.rglob('*') if p.suffix.lower() in IMAGE_SUFFIXES)
    if path.is_file() and path.suffix.lower() == '.txt':
        result = []
        for raw in path.read_text(encoding='utf-8-sig').splitlines():
            raw = raw.strip()
            if raw:
                result.append(_resolve_existing(raw, path.parent))
        return result
    if path.suffix.lower() in IMAGE_SUFFIXES:
        return [path.resolve()]
    raise FileNotFoundError(f'cannot expand image split entry: {entry!r} -> {path}')


def split_images(yaml_path: Path, data: dict, root: Path, split: str) -> list[Path]:
    if split not in data:
        raise KeyError(f'{yaml_path} has no {split!r} entry')
    images = _expand_image_entry(data[split], root, yaml_path.parent)
    return sorted(dict.fromkeys(images))


def _relative_after_images(image: Path, root: Path) -> Path:
    try:
        rel = image.relative_to(root)
    except ValueError:
        rel = Path(image.name)
    parts = list(rel.parts)
    if parts and parts[0].lower() in {'images', 'imgs'}:
        parts = parts[1:]
    return Path(*parts) if parts else Path(image.name)


def label_path(image: Path, root: Path) -> Path:
    rel = _relative_after_images(image, root)
    return (root / 'labels' / rel).with_suffix('.txt')


def mask_path(image: Path, root: Path, data: dict) -> Optional[Path]:
    raw = data.get('mask_dir')
    if not raw:
        return None
    base = Path(str(raw)).expanduser()
    if not base.is_absolute():
        base = root / base
    rel = _relative_after_images(image, root)
    return (base / rel).with_suffix(str(data.get('mask_suffix', '.png')))


def _read_boxes(path: Path) -> list[tuple[int, float, float, float, float]]:
    boxes = []
    if not path.is_file():
        return boxes
    for line_number, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5:
            raise ValueError(f'{path}:{line_number}: expected 5 fields, got {len(fields)}')
        cls, cx, cy, width, height = map(float, fields)
        boxes.append((int(cls), cx, cy, width, height))
    return boxes


def _image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.size


def _sha256(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_dataset(focus_yaml, owt_yaml=None, splits=('train', 'val'), output=None) -> dict:
    focus_path, focus_data, focus_root = load_data_yaml(focus_yaml)
    report = {
        'focus_yaml': str(focus_path),
        'focus_root': str(focus_root),
        'mask_required': bool(focus_data.get('mask_required', False)),
        'splits': {},
        'fairness': None,
    }

    focus_inventory = {}
    for split in splits:
        images = split_images(focus_path, focus_data, focus_root, split)
        focus_inventory[split] = images
        stats = {
            'images': len(images), 'missing_images': 0, 'missing_labels': 0,
            'missing_masks': 0, 'unreadable_masks': 0, 'constant_masks': 0,
            'soft_masks': 0, 'boxes': 0, 'small_boxes': 0,
            'box_hit': 0, 'box_center_hit': 0, 'small_box_hit': 0,
            'mask_positive_pixels': 0, 'mask_pixels': 0,
            'by_class': {},
        }
        for image in images:
            if not image.is_file():
                stats['missing_images'] += 1
                continue
            labels = label_path(image, focus_root)
            if split != 'test' and not labels.is_file():
                stats['missing_labels'] += 1
            boxes = _read_boxes(labels)
            paired = mask_path(image, focus_root, focus_data)
            if paired is None or not paired.is_file():
                stats['missing_masks'] += 1
                continue
            try:
                with Image.open(paired) as mask_image:
                    mask = np.asarray(mask_image)
            except (OSError, ValueError):
                mask = None
            if mask is None or mask.ndim != 2:
                stats['unreadable_masks'] += 1
                continue
            positive = mask > 0
            unique = np.unique(mask)
            stats['constant_masks'] += int(unique.size == 1)
            stats['soft_masks'] += int(unique.size > 2)
            stats['mask_positive_pixels'] += int(positive.sum())
            stats['mask_pixels'] += int(mask.size)
            if not boxes:
                continue
            image_w, image_h = _image_size(image)
            mh, mw = mask.shape
            for class_id, cx, cy, bw, bh in boxes:
                stats['boxes'] += 1
                is_small = (bw * image_w) * (bh * image_h) < 32.0 ** 2
                stats['small_boxes'] += int(is_small)
                x0 = max(0, min(mw - 1, int(np.floor((cx - bw / 2) * mw))))
                y0 = max(0, min(mh - 1, int(np.floor((cy - bh / 2) * mh))))
                x1 = max(x0 + 1, min(mw, int(np.ceil((cx + bw / 2) * mw))))
                y1 = max(y0 + 1, min(mh, int(np.ceil((cy + bh / 2) * mh))))
                hit = bool(positive[y0:y1, x0:x1].any())
                px = max(0, min(mw - 1, int(cx * mw)))
                py = max(0, min(mh - 1, int(cy * mh)))
                stats['box_hit'] += int(hit)
                stats['box_center_hit'] += int(positive[py, px])
                stats['small_box_hit'] += int(is_small and hit)
                class_stats = stats['by_class'].setdefault(str(class_id), {
                    'boxes': 0, 'box_hit': 0, 'center_hit': 0,
                    'small_boxes': 0, 'small_box_hit': 0,
                    'input_side_sum': 0.0, 'input_side_under4': 0,
                })
                input_side = ((bw * image_w) * (bh * image_h)) ** 0.5 * 640.0 / max(image_w, image_h)
                class_stats['boxes'] += 1
                class_stats['box_hit'] += int(hit)
                class_stats['center_hit'] += int(positive[py, px])
                class_stats['small_boxes'] += int(is_small)
                class_stats['small_box_hit'] += int(is_small and hit)
                class_stats['input_side_sum'] += float(input_side)
                class_stats['input_side_under4'] += int(input_side < 4.0)

        stats['occupancy'] = (stats['mask_positive_pixels'] / stats['mask_pixels']
                              if stats['mask_pixels'] else None)
        stats['box_hit_rate'] = stats['box_hit'] / stats['boxes'] if stats['boxes'] else None
        stats['box_center_hit_rate'] = (stats['box_center_hit'] / stats['boxes'] if stats['boxes'] else None)
        stats['small_box_hit_rate'] = (stats['small_box_hit'] / stats['small_boxes']
                                       if stats['small_boxes'] else None)
        report['splits'][split] = stats
        for class_stats in stats['by_class'].values():
            count = max(class_stats['boxes'], 1)
            class_stats['box_hit_rate'] = class_stats['box_hit'] / count
            class_stats['center_hit_rate'] = class_stats['center_hit'] / count
            class_stats['mean_input_side_px'] = class_stats['input_side_sum'] / count
            class_stats['input_side_under4_rate'] = class_stats['input_side_under4'] / count

    if owt_yaml:
        owt_path, owt_data, owt_root = load_data_yaml(owt_yaml)
        fairness = {'owt_yaml': str(owt_path), 'owt_root': str(owt_root), 'splits': {}}
        for split in splits:
            base_images = split_images(owt_path, owt_data, owt_root, split)
            focus_map = {_relative_after_images(p, focus_root).as_posix(): p for p in focus_inventory[split]}
            base_map = {_relative_after_images(p, owt_root).as_posix(): p for p in base_images}
            common = sorted(focus_map.keys() & base_map.keys())
            label_mismatch = 0
            for key in common:
                if _sha256(label_path(focus_map[key], focus_root)) != _sha256(label_path(base_map[key], owt_root)):
                    label_mismatch += 1
            fairness['splits'][split] = {
                'focus_images': len(focus_map), 'owt_images': len(base_map),
                'only_focus': len(focus_map.keys() - base_map.keys()),
                'only_owt': len(base_map.keys() - focus_map.keys()),
                'label_hash_mismatch': label_mismatch,
            }
        report['fairness'] = fairness

    if output:
        output_path = Path(output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


def _failures(report: dict, min_box_hit: float) -> list[str]:
    failures = []
    if not report['mask_required']:
        failures.append('focus data YAML must set mask_required: true')
    for split, stats in report['splits'].items():
        if stats['images'] == 0:
            failures.append(f'{split}: images=0')
        if split != 'test' and stats['boxes'] == 0:
            failures.append(f'{split}: boxes=0')
        for key in ('missing_images', 'missing_labels', 'missing_masks', 'unreadable_masks'):
            if stats[key]:
                failures.append(f'{split}: {key}={stats[key]}')
        if stats['box_hit_rate'] is not None and stats['box_hit_rate'] < min_box_hit:
            failures.append(f'{split}: box_hit_rate={stats["box_hit_rate"]:.4f} < {min_box_hit:.4f}')
    fairness = report.get('fairness')
    if fairness:
        for split, stats in fairness['splits'].items():
            for key in ('only_focus', 'only_owt', 'label_hash_mismatch'):
                if stats[key]:
                    failures.append(f'fairness/{split}: {key}={stats[key]}')
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--focus-yaml', default='sds_data_exp_recal.yaml')
    parser.add_argument('--owt-yaml', default=None)
    parser.add_argument('--splits', nargs='+', default=['train', 'val'])
    parser.add_argument('--output', default='runs/prior_audit.json')
    parser.add_argument('--min-box-hit', type=float, default=0.95,
                        help='minimum fraction of GT boxes touched by a non-zero prior pixel')
    parser.add_argument('--strict', action='store_true', help='return exit code 2 when an audit check fails')
    args = parser.parse_args()
    report = audit_dataset(args.focus_yaml, args.owt_yaml, args.splits, args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    failures = _failures(report, args.min_box_hit)
    if failures:
        print('\nAUDIT FAILURES:', file=sys.stderr)
        for item in failures:
            print(f'  - {item}', file=sys.stderr)
        return 2 if args.strict else 0
    print('\nAUDIT PASS')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
