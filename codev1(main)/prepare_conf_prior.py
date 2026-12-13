# -*- coding: utf-8 -*-
r"""从背景过滤模块输出的逐像素置信度 txt 构建「软置信度先验 mask」(SeaDroneSee 版)。

数据来源
--------
D:\Seadronesee\背景过滤\输出\AS（data）_{train,val,test} 下每个 {stem}.txt 记录
该图被 SafeBackground 背景过滤模型保留的候选(前景)像素, 文件头含网格尺寸信息
(由 D:\Seadronesee\背景过滤\826_off.py 的 write_output_txt 写出):

    # image_w=3840
    # image_h=2160
    # grid_w=960
    # grid_h=540
    ...
    x  y  d0  d1  margin  raw_unclassified      (tab 分隔, 无行号)

其中:
  - x, y     = 降采样网格坐标(网格最长边 960, 4K 图对应 960×540)
  - d0       = 到最近"背景原型"的余弦距离(越大 = 越不像背景 = 越确信是前景)
  - d1       = 到次近背景原型的距离
  - margin   = (d1 - d0) / (d0 + d1 + eps), 接近 1 表示"明确匹配单一背景原型"
  - 采样密度两种均可: 棋盘格 (x+y 偶数) 或减半后的「x、y 均为偶数」
    (resume_run.py 的密度减半), fill_checkerboard 迭代补全两种模式都支持

置信度设计(有界, 差异不过大)
----------------------------
    conf_signal = d0 * (1 - margin)          # 离背景越远、最近两原型越接近 -> 越确信前景
按单张图前景像素做 min-max 归一化到 [0, 1], 再映射到 [0.5, 1.0]:
    conf = 0.5 + 0.5 * norm
即: 背景 = 0, 前景 = 0.5 ~ 1.0(最弱与最强前景最多差 2 倍, 不会出现 0.99 vs 0.01)。

输出
----
datasets/conf_prior/masks/{split}/{stem}.png   (uint8 灰度: 0=背景, 128~255=前景置信度)
datasets/conf_prior/manifest.json
mask 尺寸 = 各图 txt 的网格尺寸(保持图片宽高比, 如 960×540); 检测器数据加载层
(load_spatial_mask / LetterBox)会与图片同步 INTER_NEAREST 缩放 + 0 填充到输入尺寸。
"""
import json
import os
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
# 背景过滤模块输出根(背景过滤2 的输出), 含 AS（data）_{train,val,test}
BG_FILTER_OUT = Path(r'D:\Seadronesee\背景过滤2\输出')
OUT = PROJECT_ROOT / 'datasets' / 'conf_prior' / 'masks'
SPLITS = ('train', 'val', 'test')
CONF_LO = 0.5   # 前景置信度下界(背景=0, 前景下限 0.5)
CONF_HI = 1.0   # 前景置信度上界
PROGRESS_INTERVAL = 5.0
MAX_HEADER_LINES = 64  # 最多扫这么多行注释头找网格尺寸
PRIOR_VERSION = 'soft-confidence-prior-seadronesee-v2-cache-safe'


def _parse_header(txt_path: Path) -> tuple[int, int]:
    """从 txt 头部注释解析 (grid_w, grid_h); 解析失败返回 (0, 0)。

    头部由背景过滤模块 826_off.py 的 write_output_txt 写出, 格式:
        # image_w=3840
        # grid_w=960
    老版本 txt 可能没有这些行, 调用方需回退到按数据坐标推断。
    """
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
    """鲁棒解析数据行, 返回 [N, 6] float 数组; 坏文件返回空。

    与背景过滤模块的输出契约: 注释行以 '# ' 开头, 数据行为
    `x y d0 d1 margin raw`(tab 分隔)。对并发写入残留的空字节/坏行做去脏处理。
    """
    import io
    import warnings as _w
    try:
        with _w.catch_warnings():
            _w.simplefilter('ignore')
            return np.loadtxt(txt_path, comments='#', ndmin=2)  # [N, 6]
    except Exception:
        try:
            raw = txt_path.read_bytes().replace(b'\x00', b'')  # 去并发写入残留空字节
            with _w.catch_warnings():
                _w.simplefilter('ignore')
                return np.genfromtxt(io.BytesIO(raw), comments='#', invalid_raise=False, ndmin=2)
        except Exception:
            return np.empty((0, 6))


def fill_checkerboard(mask: np.ndarray, max_iter: int = 3) -> np.ndarray:
    """把稀疏采样点迭代补全成连续前景区域(4 邻域最大值传播, 只填零像素)。

    兼容任意稀疏采样模式: 棋盘格 (x+y 偶数, 50%) 1 轮即补全;
    「x、y 均为偶数」的 1/4 密度采样(SeaDroneSee 减半后)2 轮补全
    (第1轮填 (偶,奇)/(奇,偶), 第2轮填 (奇,奇))。
    只把 0 像素填成邻居最大值, 已有置信度不变; 区域边界最多向外扩
    max_iter 个网格像素(默认 3, 约等于采样间距, 不会形成大面积晕圈);
    前景置信度始终落在 [0.5, 1.0](背景=0), 不会出现插值型低置信伪前景。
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
    """读一个 txt, 返回 [grid_h, grid_w] uint8 软置信度 mask(0=背景, 128~255=前景置信度)。

    txt 无数据 = 整图被判为背景 -> 返回全 0(全背景, 检测器不检测任何目标)。
    对损坏文件(并发写入残留的空字节/坏行)做鲁棒处理: 去空字节 -> genfromtxt 跳过坏行
    -> 仍失败则视为全背景(全 0), 保证每个 txt 都能产出 mask, 不因个别坏文件中断。
    """
    txt_path = Path(txt_path)
    data = _parse_rows(txt_path)
    gw, gh = _parse_header(txt_path)
    if data.size == 0 or data.ndim != 2 or data.shape[1] < 5:
        if gh > 0 and gw > 0:
            return np.zeros((gh, gw), dtype=np.uint8)
        # 无数据且头部无网格信息: 用文件名对应的图片尺寸推断(兜底, 极少发生)
        return np.zeros((540, 960), dtype=np.uint8)

    x = data[:, 0].astype(np.int64)
    y = data[:, 1].astype(np.int64)
    d0 = data[:, 2]
    margin = data[:, 4]
    # 过滤坏行产生的 NaN(genfromtxt 对缺失列填 NaN)
    ok = np.isfinite(d0) & np.isfinite(margin)
    if not ok.all():
        x, y, d0, margin = x[ok], y[ok], d0[ok], margin[ok]
    if x.size == 0:
        if gh > 0 and gw > 0:
            return np.zeros((gh, gw), dtype=np.uint8)
        return np.zeros((540, 960), dtype=np.uint8)

    if gh <= 0 or gw <= 0:
        # 头部缺网格尺寸(老版 txt): 按数据坐标推断, 取最大坐标+1 并向上取偶数
        gh = int((y.max() + 1 + 1) // 2 * 2)
        gw = int((x.max() + 1 + 1) // 2 * 2)

    conf_signal = d0 * (1.0 - margin)
    lo = float(conf_signal.min())
    hi = float(conf_signal.max())
    if hi - lo > 1e-8:
        norm = (conf_signal - lo) / (hi - lo)
    else:
        norm = np.full_like(conf_signal, 0.5)
    conf = CONF_LO + (CONF_HI - CONF_LO) * norm  # [0.5, 1.0]

    mask = np.zeros((gh, gw), dtype=np.float32)
    ok = (x >= 0) & (x < gw) & (y >= 0) & (y < gh)
    # 同一点被多条数据行覆盖时取最大置信度(降采样投影/去重时保持前景)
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
    """处理一个 split; 只跳过版本正确、时间新且可读的 PNG。"""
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
            print(f'[{split}] {i + 1}/{n} ({pct:.1f}%) | {rate:.1f} 张/s | '
                  f'写 {written} 跳 {skipped} 空 {empty}', flush=True)
            t0 = time.time()

    return {'split': split, 'total': n, 'written': written, 'rebuilt': rebuilt, 'skipped': skipped,
            'missing': missing, 'empty': empty, 'fg_px': fg_px_sum,
            'total_px': total_px_sum, 'source': str(src)}


def build_all() -> dict:
    """Build every split and persist the algorithm version used by the cache."""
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
        print(f'=== 处理 {split} ===', flush=True)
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
