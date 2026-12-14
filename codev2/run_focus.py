# -*- coding: utf-8 -*-
"""End-to-end SeaDroneSee training entry point.

Run this file directly in PyCharm (no command line arguments are required).

Pipeline
--------
1. Build ``datasets/sds`` from SeaDroneSee COCO annotations (images are linked;
   labels are converted to YOLO format).
2. Convert the upstream background-filter output into soft foreground priors in
   ``datasets/conf_prior_sds/masks``.
3. Recalibrate the priors (subtract the 128 base level, per-image p99
   normalization) into ``datasets/conf_prior_sds/masks_recal``.
4. Write ``sds_data_exp_recal.yaml`` with relative paths.
5. Run training ``REPEATS`` times; every run creates a new timestamped output
   directory under ``runs/``.

External data paths can be overridden with the ``SDS_IMAGE_ROOT`` and
``SDS_BG_OUT`` environment variables.
"""
import gc
import os
import sys
import time
import traceback
from pathlib import Path

from run_experiment import main

ROOT = Path(__file__).resolve().parent

EPOCHS = int(os.getenv('FOCUS_EPOCHS', '150'))
REPEATS = int(os.getenv('FOCUS_REPEATS', '2'))

# Optional delayed start (hours). Zero starts immediately.
DELAY_HOURS = float(os.getenv('FOCUS_DELAY_HOURS', '0'))
DELAY_NOTICE_MINUTES = 30

# Input data (read-only).
SDS_IMAGE_ROOT = Path(os.getenv('SDS_IMAGE_ROOT', str(ROOT / 'data' / 'SeaDroneSee')))
SDS_BG_OUT = Path(os.getenv('SDS_BG_OUT', str(ROOT / 'data' / 'sds_bg_output')))
SDS_SPLITS = ('train', 'val', 'test')
CLASS_NAMES = ['swimmer', 'boat', 'jetski', 'life_saving_appliances', 'buoy']

# Project outputs.
PRIOR_ROOT = ROOT / 'datasets' / 'conf_prior_sds'
RAW_MASK_DIR = PRIOR_ROOT / 'masks'
RECAL_MASK_DIR = PRIOR_ROOT / 'masks_recal'
DATA_YAML = ROOT / 'sds_data_exp_recal.yaml'

# Prior recalibration settings.
RECAL_MODE = os.getenv('FOCUS_RECAL_MODE', 'floor_pct')
RECAL_PCT = float(os.getenv('FOCUS_RECAL_PCT', '99.0'))
MASK_PLATEAU = 128.0 / 255.0


def _recal_stamp():
    """Return the cache stamp path for the current recalibration settings."""
    return RECAL_MASK_DIR / f'.stamp_{RECAL_MODE}_{RECAL_PCT:g}'


def _argv(epochs, data):
    """Keep other CLI arguments and replace --epochs and --data."""
    args, skip = [], False
    for arg in sys.argv[1:]:
        if skip:
            skip = False
            continue
        if arg in ('--epochs', '--data'):
            skip = True
            continue
        if arg.startswith('--epochs=') or arg.startswith('--data='):
            continue
        args.append(arg)
    return [sys.argv[0], '--epochs', str(epochs), '--data', str(data)] + args


def _release_memory():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def wait_before_start(hours=DELAY_HOURS):
    """Sleep before starting; PyCharm's Stop button interrupts this loop safely."""
    if hours <= 0:
        return
    from datetime import datetime, timedelta

    total = float(hours) * 3600.0
    deadline = time.monotonic() + total
    start_at = (datetime.now() + timedelta(seconds=total)).strftime('%Y-%m-%d %H:%M:%S')
    print(f'[run_focus_A] delayed start: {hours:g} h, ETA {start_at}', flush=True)
    last_notice = time.monotonic()
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            break
        if time.monotonic() - last_notice >= DELAY_NOTICE_MINUTES * 60:
            last_notice = time.monotonic()
            eta = (datetime.now() + timedelta(seconds=left)).strftime('%H:%M:%S')
            print(f'[run_focus_A] {left / 3600:.2f} h remaining, ETA {eta}', flush=True)
        time.sleep(min(30.0, left))
    print(f'[run_focus_A] delay finished, starting at {datetime.now():%H:%M:%S}', flush=True)


def ensure_sds_dataset():
    """Build datasets/sds from COCO annotations when needed."""
    if not SDS_IMAGE_ROOT.is_dir():
        raise FileNotFoundError(f'SeaDroneSee source directory not found: {SDS_IMAGE_ROOT}')
    import prepare_sds_data as S
    S.DATASET_ROOT = SDS_IMAGE_ROOT
    S.ANN_DIR = SDS_IMAGE_ROOT / 'annotations'
    S.IMG_DIR = SDS_IMAGE_ROOT / 'images'
    print('[run_focus_A] checking SeaDroneSee dataset (datasets/sds) ...', flush=True)
    t0 = time.time()
    manifest = S.ensure_sds_data()
    print(f'[run_focus_A] dataset ready in {time.time() - t0:.1f}s', flush=True)
    return manifest


def ensure_soft_prior():
    """Generate soft foreground masks from the background-filter output."""
    # Import ultralytics first so OpenCV path helpers for non-ASCII paths are
    # initialized before PNG files are written.
    import ultralytics  # noqa: F401
    import prepare_conf_prior as P

    if not SDS_BG_OUT.is_dir():
        raise FileNotFoundError(f'background-filter output not found: {SDS_BG_OUT}')
    print(f'[run_focus_A] building soft prior masks: {SDS_BG_OUT}\n'
          f'[run_focus_A]                       -> {RAW_MASK_DIR}', flush=True)
    t0 = time.time()
    P.BG_FILTER_OUT = SDS_BG_OUT
    P.OUT = RAW_MASK_DIR
    manifest = P.build_all()
    for split in SDS_SPLITS:
        s = manifest['splits'][split]
        print(f'[run_focus_A]   {split}: total {s["total"]} | written {s["written"]} / '
              f'rebuilt {s["rebuilt"]} / skipped {s["skipped"]} / failed {s["missing"]} / '
              f'empty {s["empty"]}', flush=True)
        if s['total'] == 0:
            raise RuntimeError(f'{split}: no usable txt files in {SDS_BG_OUT / ("AS（data）_" + split)}')
        if s['missing']:
            raise RuntimeError(f'{split}: {s["missing"]} masks failed to build, see [ERROR] lines above')
    print(f'[run_focus_A] soft priors ready in {time.time() - t0:.1f}s', flush=True)
    return manifest


def _recalibrate_mask(mask_u8, pct=RECAL_PCT):
    """Subtract the 128 floor and normalize each image by its pct percentile."""
    import numpy as np

    if RECAL_MODE == 'none':
        return mask_u8
    q = mask_u8.astype(np.float32) / 255.0
    q = np.clip((q - MASK_PLATEAU) / (1.0 - MASK_PLATEAU), 0.0, 1.0)
    if RECAL_MODE == 'floor_pct':
        hi = float(np.percentile(q, pct))
        if hi < 1e-6:
            q = np.zeros_like(q)
        else:
            q = np.clip(q / hi, 0.0, 1.0)
    elif RECAL_MODE != 'floor':
        raise ValueError(f'unsupported RECAL_MODE: {RECAL_MODE!r}')
    return np.clip(np.round(q * 255.0), 0, 255).astype(np.uint8)


def _imread_png(path):
    """Read a PNG through NumPy so non-ASCII Windows paths work."""
    import cv2
    import numpy as np

    buf = np.fromfile(str(path), dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)


def _imwrite_png(path, image):
    """Write a PNG through NumPy so non-ASCII Windows paths work."""
    import cv2

    ok, buf = cv2.imencode('.png', image)
    if not ok:
        raise OSError(f'cv2.imencode failed: {path}')
    buf.tofile(str(path))


def recalibrate_prior():
    """Write recalibrated masks to masks_recal, rebuilding when settings change."""
    if RECAL_MODE == 'none':
        print('[prior/recal] RECAL_MODE=none, using raw masks', flush=True)
        return RAW_MASK_DIR
    if not RAW_MASK_DIR.is_dir():
        raise FileNotFoundError(f'raw prior directory not found: {RAW_MASK_DIR} (run ensure_soft_prior first)')

    print('=' * 70, flush=True)
    print(f'[prior/recal] mode={RECAL_MODE} pct={RECAL_PCT:g}', flush=True)
    print('=' * 70, flush=True)
    t0 = time.time()
    written = skipped = 0
    stamp = _recal_stamp()
    force = not stamp.is_file()
    if force:
        for old in RECAL_MASK_DIR.glob('.stamp_*'):
            old.unlink(missing_ok=True)
        for split in SDS_SPLITS:
            for old in (RECAL_MASK_DIR / split).glob('*.png'):
                old.unlink(missing_ok=True)
        print(f'[prior/recal] settings changed ({RECAL_MODE}, p{RECAL_PCT:g}); rebuilding masks_recal',
              flush=True)

    for split in SDS_SPLITS:
        src = RAW_MASK_DIR / split
        dst = RECAL_MASK_DIR / split
        dst.mkdir(parents=True, exist_ok=True)
        files = sorted(src.glob('*.png')) if src.is_dir() else []
        split_written = 0
        for i, path in enumerate(files):
            out = dst / path.name
            if not force and out.is_file() and out.stat().st_mtime_ns >= path.stat().st_mtime_ns:
                skipped += 1
                continue
            mask = _imread_png(path)
            if mask is None or mask.ndim != 2:
                raise OSError(f'cannot read raw mask: {path}')
            tmp = out.with_name(out.stem + '.tmp.png')
            _imwrite_png(tmp, _recalibrate_mask(mask))
            tmp.replace(out)
            written += 1
            split_written += 1
            if (i + 1) % 2000 == 0:
                print(f'[prior/recal] {split}: {i + 1}/{len(files)}', flush=True)
        print(f'[prior/recal] {split}: {len(files)} files, wrote {split_written}', flush=True)

    RECAL_MASK_DIR.mkdir(parents=True, exist_ok=True)
    stamp.write_text(f'{RECAL_MODE} pct={RECAL_PCT:g}\n', encoding='utf-8')
    print(f'[prior/recal] done: wrote {written}, skipped {skipped}, '
          f'{time.time() - t0:.1f}s -> {RECAL_MASK_DIR}', flush=True)
    return RECAL_MASK_DIR


def verify_pairs():
    """Verify that every image has a paired prior mask."""
    image_root = ROOT / 'datasets' / 'sds' / 'images'
    missing = {}
    for split in SDS_SPLITS:
        images = sorted(p for p in (image_root / split).glob('*')
                        if p.is_file() and p.suffix.casefold() in {'.jpg', '.jpeg', '.png'})
        if not images:
            raise FileNotFoundError(f'{split}: no images in {image_root / split}')
        lacked = [p.name for p in images if not (RECAL_MASK_DIR / split / f'{p.stem}.png').is_file()]
        print(f'[run_focus_A] pair check {split}: images {len(images)}, missing masks {len(lacked)}',
              flush=True)
        if lacked:
            missing[split] = lacked[:10]
    if missing:
        raise RuntimeError(f'images without masks (first 10 shown): {missing}')
    return True


def write_data_yaml():
    """Write the SeaDroneSee data configuration used by the trainer."""
    names = '\n'.join(f'  {i}: {name}' for i, name in enumerate(CLASS_NAMES))
    text = (
        '# SeaDroneSee dataset configuration for the foreground-prior model.\n'
        f'path: {Path("datasets", "sds").as_posix()}\n'
        'train: images/train\n'
        'val: images/val\n'
        'test: images/test\n'
        f'nc: {len(CLASS_NAMES)}\n'
        'names:\n'
        f'{names}\n'
        f'mask_dir: {Path("..", "conf_prior_sds", "masks_recal").as_posix()}\n'
        'mask_suffix: .png\n'
        'mask_required: true\n'
        'mask_from_image: false\n'
        'mask_fill_bgr: [67, 54, 123]\n'
        'mask_color_tolerance: 8\n'
    )
    DATA_YAML.write_text(text, encoding='utf-8')
    print(f'[run_focus_A] data config written: {DATA_YAML}', flush=True)
    return DATA_YAML


def prepare_data():
    """Prepare images, soft priors, recalibration, pair checks and data YAML."""
    ensure_sds_dataset()
    ensure_soft_prior()
    recalibrate_prior()
    verify_pairs()
    return write_data_yaml()


def run_all():
    data_yaml = prepare_data()
    failed = []
    for index in range(1, REPEATS + 1):
        print(f'\n{"=" * 60}\n'
              f'[run_focus_A] run {index}/{REPEATS}: epochs={EPOCHS}, data={data_yaml.name}\n'
              f'{"=" * 60}', flush=True)
        sys.argv = _argv(EPOCHS, data_yaml)
        try:
            main(default_method='fixed', default_action='train')
        except Exception:
            failed.append(index)
            traceback.print_exc()
            print(f'[run_focus_A] run {index}/{REPEATS} failed; continuing', flush=True)
        finally:
            _release_memory()
        print(f'[run_focus_A] run {index}/{REPEATS} finished', flush=True)
    print(f'\n[run_focus_A] finished: {REPEATS - len(failed)}/{REPEATS} succeeded', flush=True)
    if failed:
        raise SystemExit(f'[run_focus_A] failed runs: {failed}')


if __name__ == '__main__':
    # Keep the loop under __main__: on Windows, DataLoader workers re-import the
    # module and must not recursively start the training loop.
    wait_before_start()
    run_all()
