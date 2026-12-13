# -*- coding: utf-8 -*-
r"""Focus A 训练入口 —— 面向 SeaDroneSee 数据集。

数据来源
--------
  图像/标注: D:\Seadronesee\Compressed Version
      annotations/instances_{train,val}.json  -> YOLO 标签(5 类, cls 0..4)
      images/{train,val,test}/*.jpg           -> 硬链接进 datasets/sds(不占额外磁盘)
      test 官方无标注, 只链接图片(仅推理用, 不参与训练指标)。

  前景先验: D:\Seadronesee\SDS背景过滤\背景过滤\输出\AS（data）_{train,val,test}
      背景过滤模块输出的逐像素 d0/d1/margin txt, 由 prepare_conf_prior 换算成
      软置信度 mask(0=背景, 128~255=前景置信度)。

每次 Run 依次执行
------------------
  1. 构建 datasets/sds(已就绪则跳过);
  2. 生成软置信度 mask -> datasets/conf_prior_sds/masks;
  3. 重标定(减 128 底板 + 每图 p99 归一化) -> datasets/conf_prior_sds/masks_recal;
  4. 写出 sds_data_exp_recal.yaml(图片 = datasets/sds, 先验 = masks_recal, nc=5);
  5. 循环 REPEATS 次训练, 每次都新建独立的 runs/fixed_train_<时间戳>/ 目录,
     已有结果不覆盖、不删除。

循环必须写在 if __name__ == '__main__' 里面: Windows 下 DataLoader 的 spawn
worker 会重新导入主模块, 没有这层保护会递归执行整个循环。
"""
import gc
import sys
import time
import traceback
from pathlib import Path

from run_experiment import main

ROOT = Path(__file__).resolve().parent

EPOCHS = 150   # 单次训练轮数
REPEATS = 3    # 循环运行次数

# ---- 数据来源(只读, 绝不修改) ----
SDS_IMAGE_ROOT = Path(r'D:\Seadronesee\Compressed Version')
SDS_BG_OUT = Path(r'D:\Seadronesee\SDS背景过滤\背景过滤\输出')
SDS_SPLITS = ('train', 'val', 'test')
CLASS_NAMES = ['swimmer', 'boat', 'jetski', 'life_saving_appliances', 'buoy']

# ---- 本项目产物目录 ----
PRIOR_ROOT = ROOT / 'datasets' / 'conf_prior_sds'
RAW_MASK_DIR = PRIOR_ROOT / 'masks'
RECAL_MASK_DIR = PRIOR_ROOT / 'masks_recal'
DATA_YAML = ROOT / 'sds_data_exp_recal.yaml'

# ---- 先验重标定参数 ----
# 原始 mask 的板底就在 128, 99% 以上像素落在 128~255, 直接喂给 decoder 近似常数;
# 重标定 = 减底板让背景严格回到 0, 再按每图 p99 拉伸前景, 恢复区分度。
RECAL_MODE = 'floor_pct'
RECAL_PCT = 99.0
MASK_PLATEAU = 128.0 / 255.0


def _recal_stamp():
    """缓存版本戳: 模式或分位数变了就必须重建, 否则会沿用旧的重标定结果。"""
    return RECAL_MASK_DIR / f'.stamp_{RECAL_MODE}_{RECAL_PCT:g}'


def _argv(epochs, data):
    """保留命令行里的其它参数, 强制替换 --epochs 与 --data。"""
    args, skip = [], False
    for arg in sys.argv[1:]:
        if skip:            # 跳过 --epochs / --data 后面跟的那个值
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
    """两次训练之间回收内存, 避免长循环里显存/内存缓存越积越多。"""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def ensure_sds_dataset():
    """构建 datasets/sds(COCO -> YOLO 标签 + 图像硬链接); 已就绪则跳过。"""
    if not SDS_IMAGE_ROOT.is_dir():
        raise FileNotFoundError(f'SeaDroneSee 数据源不存在: {SDS_IMAGE_ROOT}')
    from prepare_sds_data import ensure_sds_data
    print('[run_focus_A] 检查 SeaDroneSee 数据集(datasets/sds) ...', flush=True)
    t0 = time.time()
    manifest = ensure_sds_data()
    print(f'[run_focus_A] 数据集就绪, 用时 {time.time() - t0:.1f}s', flush=True)
    return manifest


def ensure_soft_prior():
    """从背景过滤输出生成软置信度 mask 到 datasets/conf_prior_sds/masks。

    只在本进程内改写 prepare_conf_prior 的模块级常量(BG_FILTER_OUT / OUT),
    不修改源文件, prepare_conf_prior 的默认输出不受影响。
    """
    # ultralytics 会把 cv2.imread/cv2.imwrite 换成支持中文路径的版本; 本工程目录名里
    # 有「副本」两个字, 不先导入它, prepare_conf_prior 写 PNG 会静默失败(imwrite 返回 False)。
    import ultralytics  # noqa: F401
    import prepare_conf_prior as P

    if not SDS_BG_OUT.is_dir():
        raise FileNotFoundError(f'背景过滤输出不存在: {SDS_BG_OUT}')
    print(f'[run_focus_A] 生成软置信度先验 mask: {SDS_BG_OUT}\n'
          f'[run_focus_A]                      -> {RAW_MASK_DIR}', flush=True)
    t0 = time.time()
    P.BG_FILTER_OUT = SDS_BG_OUT
    P.OUT = RAW_MASK_DIR
    manifest = P.build_all()
    for split in SDS_SPLITS:
        s = manifest['splits'][split]
        print(f'[run_focus_A]   {split}: 共 {s["total"]} 张 | 写入 {s["written"]} / '
              f'重建 {s["rebuilt"]} / 跳过 {s["skipped"]} / 失败 {s["missing"]} / '
              f'空白 {s["empty"]}', flush=True)
        if s['total'] == 0:
            raise RuntimeError(f'{split} 没有可用 txt: {SDS_BG_OUT / ("AS（data）_" + split)}')
        if s['missing']:
            raise RuntimeError(f'{split} 有 {s["missing"]} 张 mask 生成失败, 见上方 [ERROR]')
    print(f'[run_focus_A] 软置信度先验就绪, 用时 {time.time() - t0:.1f}s', flush=True)
    return manifest


def _recalibrate_mask(mask_u8, pct=RECAL_PCT):
    """原始 uint8 mask -> 有区分度的版本: 减 128 底板 + 每图按 pct 分位归一化。"""
    import numpy as np

    if RECAL_MODE == 'none':
        return mask_u8
    q = mask_u8.astype(np.float32) / 255.0
    q = np.clip((q - MASK_PLATEAU) / (1.0 - MASK_PLATEAU), 0.0, 1.0)
    if RECAL_MODE == 'floor_pct':
        hi = float(np.percentile(q, pct))
        if hi < 1e-6:
            q = np.zeros_like(q)          # 整图无前景(全背景) -> 保持全 0
        else:
            q = np.clip(q / hi, 0.0, 1.0)
    elif RECAL_MODE != 'floor':
        raise ValueError(f'未知的 RECAL_MODE: {RECAL_MODE!r}')
    return np.clip(np.round(q * 255.0), 0, 255).astype(np.uint8)


def _imread_png(path):
    """读 PNG: np.fromfile + imdecode。Windows 下 cv2.imread 打不开含中文的路径。"""
    import cv2
    import numpy as np

    buf = np.fromfile(str(path), dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)


def _imwrite_png(path, image):
    """写 PNG: imencode + ndarray.tofile, 同样避开中文路径问题。"""
    import cv2

    ok, buf = cv2.imencode('.png', image)
    if not ok:
        raise OSError(f'cv2.imencode 失败: {path}')
    buf.tofile(str(path))


def recalibrate_prior():
    """把原始 mask 重标定后写入 masks_recal(同布局), 参数变化时整目录重建。"""
    if RECAL_MODE == 'none':
        print('[prior/recal] RECAL_MODE=none, 直接使用原始 mask', flush=True)
        return RAW_MASK_DIR
    if not RAW_MASK_DIR.is_dir():
        raise FileNotFoundError(f'原始先验目录不存在: {RAW_MASK_DIR}(先跑 ensure_soft_prior)')

    print('=' * 70, flush=True)
    print(f'[prior/recal] 重标定软置信度先验 mode={RECAL_MODE} pct={RECAL_PCT:g}', flush=True)
    print('=' * 70, flush=True)
    t0 = time.time()
    written = skipped = 0
    # 用 (模式, 分位数) 做缓存版本戳: 改了参数必须重建, 否则会沿用旧的重标定结果
    stamp = _recal_stamp()
    force = not stamp.is_file()
    if force:
        for old in RECAL_MASK_DIR.glob('.stamp_*'):
            old.unlink(missing_ok=True)
        for split in SDS_SPLITS:
            for old in (RECAL_MASK_DIR / split).glob('*.png'):
                old.unlink(missing_ok=True)
        print(f'[prior/recal] 缓存版本变化({RECAL_MODE}, p{RECAL_PCT:g}), 清空 masks_recal 后重建',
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
                raise OSError(f'无法读取原始 mask: {path}')
            tmp = out.with_name(out.stem + '.tmp.png')
            _imwrite_png(tmp, _recalibrate_mask(mask))
            tmp.replace(out)
            written += 1
            split_written += 1
            if (i + 1) % 2000 == 0:
                print(f'[prior/recal] {split}: {i + 1}/{len(files)}', flush=True)
        print(f'[prior/recal] {split}: 共 {len(files)} 张, 本次写 {split_written}',
              flush=True)

    RECAL_MASK_DIR.mkdir(parents=True, exist_ok=True)
    stamp.write_text(f'{RECAL_MODE} pct={RECAL_PCT:g}\n', encoding='utf-8')
    print(f'[prior/recal] 重标定完成, 共写 {written} 张(跳过缓存 {skipped}), '
          f'用时 {time.time() - t0:.1f}s -> {RECAL_MASK_DIR}', flush=True)
    return RECAL_MASK_DIR


def verify_pairs():
    """逐 split 核对「每张图都有先验 mask」, 缺一张就报错(不静默降级)。"""
    image_root = ROOT / 'datasets' / 'sds' / 'images'
    missing = {}
    for split in SDS_SPLITS:
        images = sorted(p for p in (image_root / split).glob('*')
                        if p.is_file() and p.suffix.casefold() in {'.jpg', '.jpeg', '.png'})
        if not images:
            raise FileNotFoundError(f'{split} 没有图像: {image_root / split}')
        lacked = [p.name for p in images if not (RECAL_MASK_DIR / split / f'{p.stem}.png').is_file()]
        print(f'[run_focus_A] 配对检查 {split}: 图像 {len(images)} 张, 缺 mask {len(lacked)} 张',
              flush=True)
        if lacked:
            missing[split] = lacked[:10]
    if missing:
        raise RuntimeError(f'以下划分存在无 mask 的图像(仅列前 10): {missing}')
    return True


def write_data_yaml():
    """生成 SeaDroneSee 的 Focus A 数据配置(图片 = datasets/sds, 先验 = masks_recal)。"""
    names = '\n'.join(f'  {i}: {name}' for i, name in enumerate(CLASS_NAMES))
    text = (
        '# 由 run_focus_A - 副本.py 写出\n'
        '# 数据源: 图像/标注 = D:\\Seadronesee\\Compressed Version;'
        ' 先验 = D:\\Seadronesee\\SDS背景过滤\\背景过滤\\输出\n'
        f'path: {ROOT / "datasets" / "sds"}\n'
        'train: images/train\n'
        'val: images/val\n'
        'test: images/test\n'
        f'nc: {len(CLASS_NAMES)}\n'
        'names:\n'
        f'{names}\n'
        f'mask_dir: {RECAL_MASK_DIR}\n'
        'mask_suffix: .png\n'
        'mask_required: true\n'
        'mask_from_image: false\n'
        'mask_fill_bgr: [67, 54, 123]\n'
        'mask_color_tolerance: 8\n'
    )
    DATA_YAML.write_text(text, encoding='utf-8')
    print(f'[run_focus_A] 数据配置已写出: {DATA_YAML}', flush=True)
    return DATA_YAML


def prepare_data():
    """训练前的数据准备: 数据集 -> 软置信度 mask -> 重标定 -> 配对检查 -> 数据配置。"""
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
              f'[run_focus_A] 第 {index}/{REPEATS} 次训练开始: epochs={EPOCHS}, data={data_yaml.name}\n'
              f'{"=" * 60}', flush=True)
        sys.argv = _argv(EPOCHS, data_yaml)
        try:
            main(default_method='fixed', default_action='train')
        except Exception:
            failed.append(index)
            traceback.print_exc()
            print(f'[run_focus_A] 第 {index}/{REPEATS} 次训练失败, 继续下一次循环', flush=True)
        finally:
            _release_memory()
        print(f'[run_focus_A] 第 {index}/{REPEATS} 次训练结束', flush=True)
    print(f'\n[run_focus_A] 循环结束: 共 {REPEATS} 次, 成功 {REPEATS - len(failed)} 次, '
          f'失败 {len(failed)} 次', flush=True)
    if failed:
        raise SystemExit(f'[run_focus_A] 失败的轮次: {failed}')


if __name__ == '__main__':
    run_all()
