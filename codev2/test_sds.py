# -*- coding: utf-8 -*-
"""Validate and run inference on the SeaDroneSee dataset.

Run directly in PyCharm (Shift+F10). The script:
  1. evaluates the latest ``runs/*/weights/best.pt`` on the validation split;
  2. predicts on the unlabeled test split and saves YOLO txt predictions
     (labels include confidence scores) for submission.

Training is performed by ``run_focus_A.py``.
"""
import os
import sys
from pathlib import Path

os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['PIN_MEMORY'] = 'false'

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_YAML = ROOT / 'sds_data_exp_recal.yaml'
IMGSZ = 640
DEVICE = os.getenv('DEVICE', '0')


def find_best_pt() -> Path:
    """Return the most recently modified ``runs/*/weights/best.pt``."""
    runs = ROOT / 'runs'
    candidates = sorted(
        runs.glob('*/weights/best.pt'), key=lambda p: p.stat().st_mtime
    )
    if not candidates:
        raise SystemExit(
            '[test_sds] no trained checkpoint found at runs/*/weights/best.pt; '
            'run run_focus_A.py first.'
        )
    return candidates[-1]


def _resolve_mask_dir(data_yaml: Path) -> Path:
    import yaml

    data = yaml.safe_load(data_yaml.read_text(encoding='utf-8'))
    dataset_root = Path(data.get('path', '.'))
    if not dataset_root.is_absolute():
        dataset_root = (data_yaml.parent / dataset_root).resolve()
    mask_dir = Path(data['mask_dir'])
    if not mask_dir.is_absolute():
        mask_dir = (dataset_root / mask_dir).resolve()
    return mask_dir


def main():
    from ultralytics import RTDETR

    best = find_best_pt()
    mask_dir = _resolve_mask_dir(DATA_YAML)
    print('=' * 60, flush=True)
    print(f'[test_sds] checkpoint: {best}', flush=True)
    model = RTDETR(str(best))

    print('[test_sds] step 1/2: validation (metrics -> runs/sds_val/) ...', flush=True)
    metrics = model.val(
        data=str(DATA_YAML),
        split='val',
        imgsz=IMGSZ,
        device=DEVICE,
        batch=8,
        project='runs',
        name='sds_val',
        exist_ok=True,
    )
    print(f'[test_sds] val done: mAP50-95={metrics.box.map:.4f} | '
          f'mAP50={metrics.box.map50:.4f}', flush=True)

    print('[test_sds] step 2/2: test inference (predictions -> runs/sds_test/) ...', flush=True)
    model.predict(
        source=str(ROOT / 'datasets' / 'sds' / 'images' / 'test'),
        imgsz=IMGSZ,
        device=DEVICE,
        batch=8,
        mask_dir=str(mask_dir),
        mask_suffix='.png',
        mask_required=True,
        save_txt=True,
        save_conf=True,
        project='runs',
        name='sds_test',
        exist_ok=True,
    )
    print('[test_sds] test predictions saved to runs/sds_test/predict/labels/*.txt', flush=True)
    print('=' * 60, flush=True)


if __name__ == '__main__':
    main()
