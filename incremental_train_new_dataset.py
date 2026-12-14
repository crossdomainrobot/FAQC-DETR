# -*- coding: utf-8 -*-
r"""Incremental fine-tuning on a new dataset in Pascal VOC format.

Input layout (default ``<project>/data/incremental``):
    data/                 images (*.jpg, *.png, ...)
    label/                Pascal VOC ``<stem>.xml`` files (single class: target)
    Optional foreground prior masks can be supplied through MASK_SOURCE_DIR.

The dataset is split by filename/frame order; VAL_IMAGES evenly spaced images
are used for validation and the rest for training. Images without an XML file
are treated as negative samples.

Outputs are written to ``INCREMENTAL_OUTPUT_ROOT`` (default
``<input>/outputs/inc15ep_<timestamp>``) and never overwrite existing runs.

Environment variables:
    BASE_RUN_DIR, BASE_WEIGHTS, BASE_MODEL_YAML_SHA256,
    INCREMENTAL_DATA_ROOT, INCREMENTAL_OUTPUT_ROOT, DEVICE
"""
import csv
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['PIN_MEMORY'] = 'false'

HERE = Path(__file__).resolve().parent
_PROJECT_CANDIDATES = [HERE, HERE.parent]
ROOT = next(
    (p for p in _PROJECT_CANDIDATES
     if (p / 'ultralytics' / 'cfg' / 'models' / 'OWRT' / 'Focus_A.yaml').is_file()),
    None,
)
if ROOT is None:
    raise FileNotFoundError(
        'Project root not found (expected ultralytics/cfg/models/OWRT/Focus_A.yaml). '
        f'Tried: {[str(p) for p in _PROJECT_CANDIDATES]}'
    )
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_RUN_DIR = Path(os.getenv('BASE_RUN_DIR', str(ROOT / 'runs' / 'base')))
BASE_WEIGHTS = Path(os.getenv('BASE_WEIGHTS', str(BASE_RUN_DIR / 'weights' / 'best.pt')))
MODEL_YAML = ROOT / 'ultralytics' / 'cfg' / 'models' / 'OWRT' / 'Focus_A.yaml'
# Optional guard: when set, the model YAML must match this SHA-256.
MODEL_YAML_SHA256 = os.getenv('BASE_MODEL_YAML_SHA256')

NEW_DATASET_ROOT = Path(os.getenv('INCREMENTAL_DATA_ROOT', str(ROOT / 'data' / 'incremental')))
IMAGE_DIR = NEW_DATASET_ROOT / 'data'
LABEL_DIR = NEW_DATASET_ROOT / 'label'
OUTPUT_ROOT = Path(os.getenv('INCREMENTAL_OUTPUT_ROOT', str(NEW_DATASET_ROOT / 'outputs')))

CLASS_NAME = 'target'
CLASS_ID = 0
FALLBACK_WIDTH = 3840
FALLBACK_HEIGHT = 2160

VAL_IMAGES = 20

EPOCHS = 15
BATCH = 8
IMGSZ = 640
WORKERS = 4
DEVICE = os.getenv('DEVICE', '0')
SEED = 0

LR0 = 2e-5
LRF = 1.0
WEIGHT_DECAY = 1e-4
MOMENTUM = 0.9
# warmup_epochs is interpreted as optimizer iterations by this trainer.
WARMUP_ITERS = 100

RTDETR_RESIZE = 'stretch'
AMP = False
PATIENCE = EPOCHS + 1
SAVE_PERIOD = -1

# Optional directory containing per-image foreground prior masks (<stem>.png).
MASK_SOURCE_DIR = None

AUG = dict(
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
    degrees=0.0, translate=0.1, scale=0.5, shear=0.0, perspective=0.0,
    flipud=0.0, fliplr=0.5,
    mosaic=0.0, mixup=0.0, copy_paste=0.0, close_mosaic=0,
)

IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def sha256_file(path):
    """Compute the SHA-256 digest of a file in 1 MiB chunks."""
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    with Path(path).open('w', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False)


def unique_run_dir(base):
    """Return base, or base_1/base_2/... if it already exists."""
    base = Path(base)
    if not base.exists():
        return base
    i = 1
    while True:
        candidate = base.with_name(f'{base.name}_{i}')
        if not candidate.exists():
            return candidate
        i += 1


def frame_key(path):
    """Sort by numeric frame number in frame_<n>, falling back to filename."""
    stem = Path(path).stem
    m = re.search(r'frame_(\d+)', stem)
    return (0, int(m.group(1)), stem) if m else (1, 0, stem)


def link_or_copy(src, dst):
    """Hard-link src to dst when possible, otherwise copy."""
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _int_or(value, default):
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return int(default)


def read_voc_boxes(xml_path):
    """Read a Pascal VOC XML file and return ``(boxes, width, height)``.

    Boxes are normalized ``(cx, cy, w, h)`` tuples with class name ``target``.
    Coordinates are clipped to the image bounds.
    """
    root = ET.parse(str(xml_path)).getroot()
    width = _int_or(root.findtext('size/width'), FALLBACK_WIDTH)
    height = _int_or(root.findtext('size/height'), FALLBACK_HEIGHT)
    if width <= 0 or height <= 0:
        raise ValueError(f'invalid XML size: {xml_path} ({width}x{height})')

    boxes = []
    for obj in root.findall('object'):
        name = (obj.findtext('name') or '').strip()
        if name != CLASS_NAME:
            raise ValueError(f'{xml_path} contains unknown class {name!r}; expected {CLASS_NAME!r}')
        bb = obj.find('bndbox')
        if bb is None:
            continue
        try:
            xmin = float(bb.findtext('xmin'))
            ymin = float(bb.findtext('ymin'))
            xmax = float(bb.findtext('xmax'))
            ymax = float(bb.findtext('ymax'))
        except (TypeError, ValueError) as exc:
            raise ValueError(f'invalid bndbox in {xml_path}: {exc}') from exc

        x1 = max(0.0, min(float(width), xmin))
        y1 = max(0.0, min(float(height), ymin))
        x2 = max(0.0, min(float(width), xmax))
        y2 = max(0.0, min(float(height), ymax))
        if x2 - x1 <= 1e-6 or y2 - y1 <= 1e-6:
            continue
        boxes.append(((x1 + x2) / 2.0 / width,
                      (y1 + y2) / 2.0 / height,
                      (x2 - x1) / width,
                      (y2 - y1) / height))
    return boxes, width, height


def write_yolo_label(path, boxes):
    """Write YOLO labels; images without objects get an empty label file."""
    with Path(path).open('w', encoding='utf-8', newline='\n') as f:
        for xc, yc, w, h in boxes:
            f.write(f'{CLASS_ID} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n')


# ---------------------------------------------------------------------------
# Dataset preparation
# ---------------------------------------------------------------------------

def prepare_dataset(run_dir):
    """Convert images and VOC labels into a YOLO dataset view."""
    from PIL import Image

    dataset_dir = run_dir / 'dataset'

    image_files = sorted(
        (p for p in IMAGE_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        key=frame_key,
    )
    if len(image_files) < VAL_IMAGES:
        raise RuntimeError(f'found {len(image_files)} images, fewer than VAL_IMAGES={VAL_IMAGES}')
    if not LABEL_DIR.is_dir():
        raise FileNotFoundError(f'label directory not found: {LABEL_DIR}')

    records = []
    missing_xml = 0
    for img in image_files:
        xml_path = LABEL_DIR / f'{img.stem}.xml'
        if xml_path.is_file():
            boxes, xml_w, xml_h = read_voc_boxes(xml_path)
        else:
            boxes, xml_w, xml_h = [], FALLBACK_WIDTH, FALLBACK_HEIGHT
            missing_xml += 1

        with Image.open(img) as im:
            actual_size = im.size
        if actual_size != (xml_w, xml_h):
            raise ValueError(
                f'image size mismatch for {img.name}: actual={actual_size}, xml=({xml_w},{xml_h})'
            )

        records.append({
            'image': img,
            'stem': img.stem,
            'has_xml': xml_path.is_file(),
            'boxes': boxes,
            'width': xml_w,
            'height': xml_h,
        })

    n = len(records)
    val_indices = sorted({i * n // VAL_IMAGES for i in range(VAL_IMAGES)})
    if len(val_indices) != VAL_IMAGES:
        raise RuntimeError(f'even split failed: got {len(val_indices)} val images, expected {VAL_IMAGES}')
    val_set = set(val_indices)
    train_records = [r for i, r in enumerate(records) if i not in val_set]
    val_records = [records[i] for i in val_indices]

    splits = (('train', train_records), ('val', val_records))
    for split, recs in splits:
        img_dir = dataset_dir / 'images' / split
        lbl_dir = dataset_dir / 'labels' / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for rec in recs:
            link_or_copy(rec['image'], img_dir / rec['image'].name)
            write_yolo_label(lbl_dir / f"{rec['stem']}.txt", rec['boxes'])

    mask_info = None
    if MASK_SOURCE_DIR is not None:
        mask_src = Path(MASK_SOURCE_DIR)
        if not mask_src.is_dir():
            raise FileNotFoundError(f'MASK_SOURCE_DIR not found: {mask_src}')
        for split, recs in splits:
            mask_dir = dataset_dir / 'masks' / split
            mask_dir.mkdir(parents=True, exist_ok=True)
            for rec in recs:
                src = mask_src / f"{rec['stem']}.png"
                if not src.is_file():
                    raise FileNotFoundError(f'missing mask: {src}')
                link_or_copy(src, mask_dir / src.name)
        mask_info = {'mask_dir': 'masks', 'mask_required': True, 'mask_suffix': '.png'}

    data = {
        'path': dataset_dir.as_posix(),
        'train': 'images/train',
        'val': 'images/val',
        'nc': 1,
        'names': {0: CLASS_NAME},
    }
    if mask_info:
        data.update(mask_info)

    data_yaml = run_dir / 'data.yaml'
    with data_yaml.open('w', encoding='utf-8') as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)

    def _counts(recs):
        labeled = [r for r in recs if r['has_xml']]
        return {
            'images': len(recs),
            'labeled_images': len(labeled),
            'unlabeled_images': len(recs) - len(labeled),
            'boxes': sum(len(r['boxes']) for r in recs),
        }

    stats = {
        'image_dir': str(IMAGE_DIR),
        'label_dir': str(LABEL_DIR),
        'images_total': n,
        'labeled_images_total': sum(1 for r in records if r['has_xml']),
        'unlabeled_images_total': missing_xml,
        'boxes_total': sum(len(r['boxes']) for r in records),
        'validation_rule': f'evenly spaced {VAL_IMAGES} images by filename order: idx = i * {n} // {VAL_IMAGES}',
        'val_indices': val_indices,
        'train': _counts(train_records),
        'val': _counts(val_records),
        'has_masks': bool(mask_info),
    }
    return data_yaml, stats


# ---------------------------------------------------------------------------
# Model loading and trainer
# ---------------------------------------------------------------------------

def load_base_state_dict(path):
    """Load a checkpoint state_dict (supports ema/model, half and module. prefix)."""
    import torch

    try:
        ckpt = torch.load(str(path), map_location='cpu', weights_only=False)
    except TypeError:
        ckpt = torch.load(str(path), map_location='cpu')

    stored = None
    if isinstance(ckpt, dict):
        if ckpt.get('ema') is not None:
            stored = ckpt['ema']
        elif ckpt.get('model') is not None:
            stored = ckpt['model']
    if stored is None:
        stored = ckpt

    if isinstance(stored, torch.nn.Module):
        stored = stored.float().state_dict()
    if not isinstance(stored, dict) or not stored:
        raise TypeError(f'cannot read state_dict from checkpoint: {path}')

    state = {str(k): v for k, v in stored.items()}
    if all(k.startswith('module.') for k in state):
        state = {k[len('module.'):]: v for k, v in state.items()}
    return state


def make_incremental_trainer():
    """Build a trainer that loads base weights after constructing the model."""
    from ultralytics.models.rtdetr.train import RTDETRTrainer
    from ultralytics.nn.tasks import RTDETRDetectionModel

    class IncrementalTrainer(RTDETRTrainer):
        """Create a Focus_A model and load base best.pt weights strictly."""

        def get_model(self, cfg=None, weights=None, verbose=True):
            model = RTDETRDetectionModel(cfg or str(MODEL_YAML), nc=self.data['nc'], verbose=verbose)
            state = load_base_state_dict(BASE_WEIGHTS)
            try:
                incompatible = model.load_state_dict(state, strict=False)
            except RuntimeError as exc:
                raise RuntimeError(
                    'Base weights do not match Focus_A.yaml layer shapes.\n'
                    f'  base_weights: {BASE_WEIGHTS}\n'
                    f'  model_yaml  : {MODEL_YAML}\n'
                    f'  original error: {exc}'
                ) from exc
            if incompatible.missing_keys or incompatible.unexpected_keys:
                raise RuntimeError(
                    'Base weights do not match Focus_A.yaml.\n'
                    f'  missing_keys   : {incompatible.missing_keys[:20]}\n'
                    f'  unexpected_keys: {incompatible.unexpected_keys[:20]}'
                )
            n_params = sum(p.numel() for p in model.parameters())
            print(f'[incremental] loaded base weights: {BASE_WEIGHTS}')
            print(f'[incremental] model parameters: {n_params:,}')
            return model

    return IncrementalTrainer


# ---------------------------------------------------------------------------
# Result summary
# ---------------------------------------------------------------------------

def summarize_results(run_dir):
    """Read the best and last rows from ultralytics results.csv."""
    csv_path = run_dir / 'results.csv'
    if not csv_path.is_file():
        raise FileNotFoundError(f'results file not found: {csv_path}')

    rows = []
    with csv_path.open(encoding='utf-8') as f:
        for row in csv.DictReader(f):
            rows.append({str(k).strip(): v for k, v in row.items()})
    if not rows:
        raise RuntimeError(f'results file is empty: {csv_path}')

    key_map = {
        'epoch': 'epoch',
        'mAP50-95': 'metrics/mAP50-95(B)',
        'mAP50': 'metrics/mAP50(B)',
        'precision': 'metrics/precision(B)',
        'recall': 'metrics/recall(B)',
    }
    for key in key_map.values():
        if key not in rows[0]:
            raise KeyError(f'results.csv missing column {key!r}; columns: {list(rows[0])}')

    def _float(row, key):
        try:
            value = float(str(row[key]).strip())
        except (TypeError, ValueError):
            return None
        return value if math.isfinite(value) else None

    def _metric_row(row):
        return {
            'epoch': int(float(str(row['epoch']).strip())),
            'mAP50-95': _float(row, key_map['mAP50-95']),
            'mAP50': _float(row, key_map['mAP50']),
            'precision': _float(row, key_map['precision']),
            'recall': _float(row, key_map['recall']),
        }

    def _score(row):
        value = _float(row, key_map['mAP50-95'])
        return -1.0 if value is None else value

    best_row = max(rows, key=_score)
    return {
        'results_csv': str(csv_path),
        'epochs_completed': len(rows),
        'best_by_mAP50_95': _metric_row(best_row),
        'last': _metric_row(rows[-1]),
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    print('=' * 78)
    print('[incremental] base weights:', BASE_WEIGHTS)
    print('[incremental] dataset:', NEW_DATASET_ROOT)
    print('[incremental] output root:', OUTPUT_ROOT)
    print('=' * 78)

    for p, desc in [
        (BASE_WEIGHTS, 'base best.pt'),
        (MODEL_YAML, 'Focus_A.yaml'),
        (IMAGE_DIR, 'dataset image directory'),
        (LABEL_DIR, 'dataset label directory'),
    ]:
        if not Path(p).exists():
            raise FileNotFoundError(f'{desc} not found: {p}')

    model_yaml_sha = sha256_file(MODEL_YAML)
    if MODEL_YAML_SHA256 and model_yaml_sha != MODEL_YAML_SHA256:
        raise RuntimeError(
            'Focus_A.yaml does not match the base training configuration.\n'
            f'  expected sha256: {MODEL_YAML_SHA256}\n'
            f'  actual sha256  : {model_yaml_sha}'
        )
    base_sha_before = sha256_file(BASE_WEIGHTS)
    print(f'[incremental] base weights sha256: {base_sha_before}')

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    run_tag = time.strftime('inc15ep_%Y%m%d_%H%M%S')
    run_dir = unique_run_dir(OUTPUT_ROOT / run_tag)
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f'[incremental] output directory: {run_dir}')

    data_yaml, data_stats = prepare_dataset(run_dir)
    print('[incremental] dataset stats:', json.dumps(data_stats, ensure_ascii=False))

    recipe = dict(
        model=str(MODEL_YAML),
        data=str(data_yaml),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        nbs=BATCH,
        device=DEVICE,
        workers=WORKERS,
        seed=SEED,
        optimizer='AdamW',
        lr0=LR0,
        lrf=LRF,
        cos_lr=False,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
        warmup_epochs=WARMUP_ITERS,
        warmup_momentum=0.8,
        warmup_bias_lr=0.0,
        amp=AMP,
        deterministic=False,
        pretrained=False,
        patience=PATIENCE,
        cache=False,
        plots=False,
        save=True,
        save_period=SAVE_PERIOD,
        rtdetr_resize=RTDETR_RESIZE,
        val=True,
        project=str(OUTPUT_ROOT),
        name=run_dir.name,
        exist_ok=True,
        **AUG,
    )

    setup = {
        'base_run_dir': str(BASE_RUN_DIR),
        'base_weights': str(BASE_WEIGHTS),
        'base_weights_sha256_before': base_sha_before,
        'model_yaml': str(MODEL_YAML),
        'model_yaml_sha256': model_yaml_sha,
        'output_dir': str(run_dir),
        'data_yaml': str(data_yaml),
        'dataset': data_stats,
        'recipe': recipe,
        'note': 'Base weights are read-only; new weights are stored in this run directory.',
    }
    save_json(run_dir / 'incremental_setup.json', setup)
    print('[incremental] training configuration:')
    for key in ('epochs', 'imgsz', 'batch', 'lr0', 'warmup_epochs', 'rtdetr_resize', 'device'):
        print(f'           {key} = {recipe[key]}')

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError('PyTorch is not installed in the selected Python interpreter.') from exc
    if DEVICE != 'cpu' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available; select a CUDA-enabled PyTorch build or set DEVICE=cpu.')
    print(f'[incremental] torch={torch.__version__}, cuda={torch.cuda.is_available()}')
    if torch.cuda.is_available():
        print(f'[incremental] gpu={torch.cuda.get_device_name(0)}')

    trainer_cls = make_incremental_trainer()
    trainer = trainer_cls(overrides=recipe)
    trainer.train()

    best_path = run_dir / 'weights' / 'best.pt'
    last_path = run_dir / 'weights' / 'last.pt'
    for p in (best_path, last_path):
        if not p.is_file() or p.stat().st_size == 0:
            raise RuntimeError(f'weights missing or empty after training: {p}')

    result_info = summarize_results(run_dir)
    result_info.update({
        'note': 'weights/best.pt is selected by validation fitness; '
                'best_by_mAP50_95 is the row with the highest mAP50-95 in results.csv.',
        'weights_best': str(best_path),
        'weights_best_sha256': sha256_file(best_path),
        'weights_best_bytes': best_path.stat().st_size,
        'weights_last': str(last_path),
        'weights_last_sha256': sha256_file(last_path),
        'weights_last_bytes': last_path.stat().st_size,
        'base_weights_sha256_after': sha256_file(BASE_WEIGHTS),
    })
    save_json(run_dir / 'incremental_results.json', result_info)

    base_sha_after = result_info['base_weights_sha256_after']
    if base_sha_after != base_sha_before:
        raise RuntimeError(
            'Base best.pt changed during training; check whether it was overwritten.\n'
            f'  before: {base_sha_before}\n  after : {base_sha_after}'
        )

    best = result_info['best_by_mAP50_95']
    last = result_info['last']
    print('=' * 78)
    print('[incremental] complete')
    print(f'  new best.pt : {best_path}')
    print(f'  new last.pt : {last_path}')
    print(f'  best epoch  : {best["epoch"]}  mAP50-95={best["mAP50-95"]}  '
          f'mAP50={best["mAP50"]}  P={best["precision"]}  R={best["recall"]}')
    print(f'  last epoch  : {last["epoch"]}  mAP50-95={last["mAP50-95"]}  '
          f'mAP50={last["mAP50"]}')
    print(f'  base weights unchanged (sha256 {base_sha_after[:16]}...)')
    print('=' * 78)


if __name__ == '__main__':
    main()
