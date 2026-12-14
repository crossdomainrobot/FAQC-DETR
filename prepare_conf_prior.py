# -*- coding: utf-8 -*-
r"""Build soft foreground-prior masks from background-filter text outputs.

Input
-----
``<SDS_BG_OUT>/AS（data）_{train,val,test}/{stem}.txt`` where each file stores
the foreground candidates kept by the upstream background filter:

    # image_w=3840
    # image_h=2160
    # grid_w=960
    # grid_h=540
    x  y  d0  d1  margin  raw_unclassified

``x, y`` are grid coordinates, ``d0`` is the distance to the nearest background
prototype, ``d1`` is the distance to the second nearest prototype, and
``margin = (d1 - d0) / (d0 + d1 + eps)``. Points are sampled on a checkerboard
or on an even-coordinate grid.

Confidence design
-----------------
    signal = d0 * (1 - margin)
Normalize ``signal`` per image to [0, 1] and map to [0.5, 1.0]:
    conf = 0.5 + 0.5 * norm
Background pixels are 0, foreground pixels are 128..255 in the uint8 mask.

Output
------
``<project>/datasets/conf_prior_sds/masks/{split}/{stem}.png`` and
``datasets/conf_prior_sds/manifest.json``. Mask size equals the grid size recorded
in the txt header; the data loader resizes it with nearest-neighbour
interpolation together with the image.

Environment variables:
    ``SDS_BG_OUT``   background-filter output root
    ``CON_PRIOR_OUT`` output mask directory
"""
import json
import os
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
BG_FILTER_OUT = Path(os.getenv('SDS_BG_OUT', str(PROJECT_ROOT / 'data' / 'sds_bg_output')))
OUT = Path(os.getenv('CON_PRIOR_OUT', str(PROJECT_ROOT / 'datasets' / 'conf_prior_sds' / 'masks')))
SPLITS = ('train', 'val', 'test')
CONF_LO = 0.5
CONF_HI = 1.0
PROGRESS_INTERVAL = 5.0
MAX_HEADER_LINES = 64
PRIOR_VERSION = 'soft-confidence-prior-seadronesee-v2-cache-safe'


def _parse_header(txt_path: Path) -> tuple[int, int]:
    """Parse ``(grid_w, grid_h)`` from the leading ``#`` header lines."""
    gw = gh = 0
    try:
        with txt_path.open('r', encoding='utf-8', errors='replace') as f:
            for _ in range(MAX_HEADER_LINES):
                line = f.readline()
                if not line:
                    break
                if not line.startswith('#'):
                    break
                if line.startswith('# grid_w='):
                    gw = int(float(line.split('=', 1)[1].strip()))
                elif line.startswith('# grid_h='):
                    gh = int(float(line.split('=', 1)[1].strip()))
    except OSError:
        return 0, 0
    return gw, gh


def _parse_rows(txt_path: Path):
    """Read numeric rows as an [N, 6] array; return an empty array on failure."""
    import io
    import warnings as _w
    try:
        with _w.catch_warnings():
            _w.simplefilter('ignore')
            return np.loadtxt(txt_path, comments='#', ndmin=2)
    except Exception:
        try:
            raw = txt_path.read_bytes().replace(b'\x00', b'')
            with _w.catch_warnings():
                _w.simplefilter('ignore')
                return np.genfromtxt(io.BytesIO(raw), comments='#', invalid_raise=False, ndmin=2)
        except Exception:
            return np.empty((0, 6))


def fill_checkerboard(mask: np.ndarray, max_iter: int = 3) -> np.ndarray:
    """Fill sparse sampling holes by propagating the 4-neighbour maximum.

    Checkerboard sampling (x + y even) is filled in one pass; quarter-density
    sampling (x and y both even) is filled in two passes. Existing non-zero
    values are left unchanged and the expansion is limited to ``max_iter`` grid
    cells.
    """
    for _ in range(max_iter):
        up = np.zeros_like(mask)
        down = np.zeros_like(mask)
        left = np.zeros_like(mask)
        right = np.zeros_like(mask)
        up[1:, :] = mask[:-1, :]
        down[:-1, :] = mask[1:, :]
        left[:, 1:] = mask[:, :-1]
        right[:, :-1] = mask[:, 1:]
        max_neighbor = np.maximum(
            np.maximum(up, down), np.maximum(left, right)
        )
        filled = mask.copy()
        holes = mask == 0
        filled[holes] = max_neighbor[holes]
        if np.array_equal(filled, mask):
            break
        mask = filled
    return mask


def build_mask_from_txt(txt_path) -> np.ndarray:
    """Build one uint8 soft mask (0 = background, 128..255 = foreground)."""
    txt_path = Path(txt_path)
    data = _parse_rows(txt_path)
    gw, gh = _parse_header(txt_path)
    if data.size == 0 or data.ndim != 2 or data.shape[1] < 5:
        if gh > 0 and gw > 0:
            return np.zeros((gh, gw), dtype=np.uint8)
        return np.zeros((540, 960), dtype=np.uint8)

    x = data[:, 0].astype(np.int64)
    y = data[:, 1].astype(np.int64)
    d0 = data[:, 2]
    margin = data[:, 4]
    ok = np.isfinite(d0) & np.isfinite(margin)
    if not ok.all():
        x, y, d0, margin = x[ok], y[ok], d0[ok], margin[ok]
    if x.size == 0:
        if gh > 0 and gw > 0:
            return np.zeros((gh, gw), dtype=np.uint8)
        return np.zeros((540, 960), dtype=np.uint8)

    if gh <= 0 or gw <= 0:
        # Old txt files without a grid header: infer from the maximum coordinate.
        gh = int((y.max() + 1 + 1) // 2 * 2)
        gw = int((x.max() + 1 + 1) // 2 * 2)

    conf_signal = d0 * (1.0 - margin)
    lo = float(conf_signal.min())
    hi = float(conf_signal.max())
    if hi - lo > 1e-8:
        norm = (conf_signal - lo) / (hi - lo)
    else:
        norm = np.full_like(conf_signal, 0.5)
    conf = CONF_LO + (CONF_HI - CONF_LO) * norm

    mask = np.zeros((gh, gw), dtype=np.float32)
    ok = (x >= 0) & (x < gw) & (y >= 0) & (y < gh)
    np.maximum.at(mask, (y[ok], x[ok]), conf[ok].astype(np.float32))
    mask = fill_checkerboard(mask)
    mask_u8 = np.clip(np.round(mask * 255.0), 0, 255).astype(np.uint8)
    return mask_u8


def _valid_cached_mask(out_png: Path, txt: Path) -> Optional[np.ndarray]:
    """Return a current, readable cache entry or None when it must be rebuilt."""
    if not out_png.is_file() or out_png.stat().st_mtime_ns < txt.stat().st_mtime_ns:
        return None
    mask = cv2.imread(str(out_png), cv2.IMREAD_UNCHANGED)
    if mask is None or mask.ndim != 2:
        return None
    gw, gh = _parse_header(txt)
    if gw > 0 and gh > 0 and mask.shape != (gh, gw):
        return None
    return mask


def _write_png_atomic(path: Path, mask: np.ndarray) -> None:
    """Write a complete PNG before replacing the cache entry."""
    tmp = path.with_name(path.stem + '.tmp.png')
    if not cv2.imwrite(str(tmp), mask):
        raise OSError(f'cv2.imwrite failed: {tmp}')
    os.replace(tmp, path)


def process_split(split: str, force: bool = False) -> dict:
    """Process one split; skip only PNGs that are current and readable."""
    src = BG_FILTER_OUT / f'AS（data）_{split}'
    dst = OUT / split
    dst.mkdir(parents=True, exist_ok=True)
    txt_files = sorted(src.glob('*.txt')) if src.is_dir() else []
    if not txt_files:
        return {'split': split, 'total': 0, 'written': 0, 'rebuilt': 0, 'skipped': 0,
                'missing': 0, 'empty': 0, 'fg_px': 0, 'total_px': 0,
                'source': str(src)}

    written = skipped = rebuilt = missing = empty = 0
    fg_px_sum = 0
    total_px_sum = 0
    t0 = time.time()
    n = len(txt_files)
    for i, txt in enumerate(txt_files):
        out_png = dst / f'{txt.stem}.png'
        cached = None if force else _valid_cached_mask(out_png, txt)
        if cached is not None:
            skipped += 1
            mask = cached
        else:
            try:
                mask = build_mask_from_txt(txt)
                existed = out_png.exists()
                _write_png_atomic(out_png, mask)
            except Exception as e:
                print(f'[ERROR] {txt.name}: {e}', flush=True)
                missing += 1
                continue
            written += 1
            rebuilt += int(existed)
        fg = int((mask > 0).sum())
        fg_px_sum += fg
        total_px_sum += mask.size
        if fg == 0:
            empty += 1
        if (i + 1) % 200 == 0 or time.time() - t0 > PROGRESS_INTERVAL:
            pct = (i + 1) / n * 100
            rate = (i + 1) / max(time.time() - t0, 1e-6)
            print(f'[{split}] {i + 1}/{n} ({pct:.1f}%) | {rate:.1f} img/s | '
                  f'written {written} skipped {skipped} empty {empty}', flush=True)
            t0 = time.time()

    return {'split': split, 'total': n, 'written': written, 'rebuilt': rebuilt, 'skipped': skipped,
            'missing': missing, 'empty': empty, 'fg_px': fg_px_sum,
            'total_px': total_px_sum, 'source': str(src)}


def build_all() -> dict:
    """Build every split and persist the cache version."""
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT.parent / 'manifest.json'
    old_version = None
    if manifest_path.is_file():
        try:
            old_version = json.loads(manifest_path.read_text(encoding='utf-8')).get('version')
        except (OSError, ValueError, TypeError):
            pass
    force = old_version != PRIOR_VERSION
    if force:
        print(f'[conf_prior] cache version {old_version!r} -> {PRIOR_VERSION!r}; rebuilding', flush=True)
    stats = {}
    for split in SPLITS:
        print(f'=== processing {split} ===', flush=True)
        stats[split] = process_split(split, force=force)

    total_px = sum(s['total_px'] for s in stats.values())
    fg_px = sum(s['fg_px'] for s in stats.values())
    manifest = {
        'version': PRIOR_VERSION,
        'built_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'source': str(BG_FILTER_OUT),
        'conf_lo': CONF_LO,
        'conf_hi': CONF_HI,
        'conf_metric': 'd0*(1-margin), per-image min-max -> [0.5, 1.0]',
        'mask_resolution': 'per-image grid size (aspect preserved, longest side <= 960)',
        'splits': stats,
        'overall_occupancy': (fg_px / total_px) if total_px else 0.0,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    return manifest


def main():
    manifest = build_all()
    print(f'MANIFEST: {OUT.parent / "manifest.json"}', flush=True)
    print(f'OVERALL_OCCUPANCY: {manifest["overall_occupancy"]:.6f}', flush=True)
    print('CONF-PRIOR-DONE', flush=True)


if __name__ == '__main__':
    main()
