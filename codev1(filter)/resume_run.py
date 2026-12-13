# -*- coding: utf-8 -*-
"""背景过滤模块「一键续跑到底」入口(SeaDroneSee 4K 适配版)。

进程被外部终止(如退出码 15, 无报错直接结束)后, 在 PyCharm 里直接 Run 本文件
(Shift+F10, 解释器 D:/Seadronesee/OWT/.venv/Scripts/python.exe)即可继续:

  1. 清理历史崩溃遗留的 DataLoader 僵尸 worker(释放系统 commit 配额);
  2. 续跑 826_off.py 一键流程:
     - 训练阶段: 已完成的 epoch 通过 resume.pt 自动跳过;
     - 校准阶段(K 选择 / CCA / ConfidenceROI / 最终复核): 按 resume.pt 指纹读取
       _calib_cache/ 断点缓存; CCA 与 ConfidenceROI 扫描每 100 张快照一次,
       再次中断最多只回退 100 张;
     - val/test 推理: 跳过已完成的图片(按 data txt 是否存在判断);
  3. 续跑 filter_train.py(train 集 real 过滤图, 跳过已存在);
  4. 续跑 generate_train_data_txt.py(train 集 data TXT, 跳过已存在)。

全部完成后, 即可去跑两个检测算法(mymethodcomparison/run_new.py、OWT/train_owrt.py)。

注意: 若此前中断发生在「校准扫描」中途且当时还没有断点缓存(即本次是断点缓存
首次启用), 该扫描会从头重做一遍; 但之后的任何中断都会从最近的 100 张断点继续。

可选命令行参数(通常无需传, 直接 Run 即可):
    --delay-hours N              延迟 N 小时后开始(默认 0 = 立即开始)
    --keep-roi-debug             保留 AS（roi）_* 调试输出(默认不生成, 下游不用)
    --calibration-max-images N   校准只用前 N 张 Val 图(0=全部 1547 张;
                                 想大幅加速可设 300~500, 会牺牲少量校准精度)
    --max-test-images N          只推理前 N 张 test 图(烟测用)

性能调度: 默认把 CPU 的 85% 线程交给流水线(预留在 RESERVE_FRACTION, 保持
电脑可用), 在 numpy/OpenCV/torch 三个线程池上同时生效。
"""
import argparse
import datetime
import importlib.util
import os
import sys
import time
from pathlib import Path

# 定时启动: 默认立即开始(如需定时, 加 --delay-hours N)。
DELAY_HOURS = 0.0
# 性能调度: 流水线使用 (1 - RESERVE_FRACTION) 的 CPU 线程, 预留 15% 保持电脑可用。
RESERVE_FRACTION = 0.15

HERE = Path(__file__).resolve().parent
MODULE_PATH = HERE / "826_off.py"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def _tune_performance(reserve_fraction: float = RESERVE_FRACTION):
    """把 CPU 的 (1-reserve_fraction) 线程交给流水线, 预留部分保持电脑可用。

    必须在 numpy / torch / OpenCV 真正加载前设置环境变量(OMP/MKL/OpenBLAS
    线程池在 import 时初始化); 826_off 的 configure_runtime 不会覆盖线程数。
    """
    n_cpu = os.cpu_count() or 8
    n_threads = max(1, int(round(n_cpu * (1.0 - reserve_fraction))))
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ.setdefault(key, str(n_threads))
    try:
        import torch
        torch.set_num_threads(n_threads)
    except Exception:
        pass
    try:
        import cv2
        cv2.setNumThreads(n_threads)
    except Exception:
        pass
    print(f'[resume_run] 性能调度: {n_cpu} 核 CPU, 流水线使用 {n_threads} 线程 '
          f'(预留 {reserve_fraction:.0%} 保持电脑可用)', flush=True)


def _cleanup_zombie_workers():
    """清理历史崩溃遗留的 DataLoader spawn worker 僵尸进程。

    只杀「命令行含 spawn_main 且父进程已不存在」的孤儿, 绝不误伤正在运行的
    训练; 僵尸进程持续占用系统 commit 配额, 配额耗尽后会被系统杀进程(表现为
    无报错退出码 15), 因此续跑前必须清理。
    """
    import psutil

    me = os.getpid()
    killed = []
    try:
        for p in psutil.process_iter(['pid', 'ppid', 'name', 'cmdline']):
            try:
                pid, ppid = p.info['pid'], p.info['ppid']
                name = (p.info['name'] or '').lower()
                cmd = ' '.join(p.info['cmdline'] or [])
                if pid == me or ('python' not in name and 'python' not in cmd.lower()):
                    continue
                if 'spawn_main' not in cmd:
                    continue
                if not ppid or psutil.pid_exists(ppid):
                    continue  # 父进程存活 => 属于活训练, 不动
                p.kill()
                killed.append(pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                pass
    except Exception:
        pass
    if killed:
        print(f'[resume_run] 僵尸进程清理: 已结束 {len(killed)} 个孤儿 worker '
              f'(PID: {sorted(killed)}), 释放其占用的系统 commit 配额', flush=True)
    else:
        print('[resume_run] 僵尸进程清理: 未发现需要清理的进程', flush=True)


def _load_826():
    """以独立名称加载 826_off.py(数字开头文件名不能直接 import)。"""
    spec = importlib.util.spec_from_file_location("s826_background_resume", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _quarter_data_txts():
    """把 3 个 AS（data）_* 目录里的 txt 密度再砍半(只保留 x、y 均为偶数的点)。

    幂等、原子写: 已满足条件的文件内容不变; 文件头同步更新点位计数。
    同时清理历史中断留下的残缺 .tmp 文件(如磁盘写满时的半截文件)。
    磁盘紧张时早跑早省空间, 因此在续跑开始与结束各执行一次。
    """
    from subsample_half import subsample_quarter

    out_root = HERE / "输出"
    for split in ('train', 'val', 'test'):
        d = out_root / f'AS（data）_{split}'
        if not d.is_dir():
            continue
        stale_tmp = list(d.glob('*.tmp*'))
        for p in stale_tmp:
            try:
                p.unlink()
            except OSError:
                pass
        files = sorted(d.glob('*.txt'))
        changed = 0
        failed = 0
        for f in files:
            try:
                text = f.read_text(encoding='utf-8')
            except OSError:
                continue
            new = subsample_quarter(text)
            if new == text:
                continue
            try:
                tmp = f.with_name(f.name + '.tmp')
                tmp.write_text(new, encoding='utf-8', newline='\n')
                os.replace(tmp, f)
                changed += 1
            except OSError as exc:
                failed += 1
                print(f'[resume_run] 密度减半失败 {f.name}: {exc}', flush=True)
        print(f'[resume_run] {split} data txt 密度减半: 处理 {changed}/{len(files)} 个'
              f'(清理残缺 tmp {len(stale_tmp)} 个, 失败 {failed} 个)', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="背景过滤模块一键续跑到底")
    parser.add_argument("--delay-hours", type=float, default=DELAY_HOURS,
                        help=f"延迟 N 小时后开始(默认 {DELAY_HOURS} 小时; 0=立即)")
    parser.add_argument("--keep-roi-debug", action="store_true",
                        help="保留 AS（roi）_* 调试输出(默认不生成)")
    parser.add_argument("--calibration-max-images", type=int, default=0,
                        help="ROI 校准只用前 N 张 Val 图(0=全部; 想加速设 300~500)")
    parser.add_argument("--max-test-images", type=int, default=0,
                        help="只推理前 N 张 test 图(烟测用)")
    args = parser.parse_args(argv)

    t0 = time.time()
    print('=' * 70, flush=True)
    print('[resume_run] 背景过滤模块续跑开始', flush=True)

    # ---- 性能调度: 85% 线程给流水线, 预留 15% 保持电脑可用(须在重库加载前) ----
    _tune_performance()

    # ---- 定时启动: 先休眠到指定时间 ----
    delay = float(args.delay_hours)
    if delay > 0:
        deadline = t0 + delay * 3600.0
        start_at = datetime.datetime.fromtimestamp(deadline)
        print(f'[resume_run] 定时启动: {delay:.1f} 小时后开始'
              f'(约 {start_at:%m-%d %H:%M:%S}), 现在休眠; 关闭本进程即可取消...',
              flush=True)
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                break
            time.sleep(min(600.0, remaining))
            remaining = deadline - time.time()
            if remaining > 600:
                print(f'[resume_run] 距开始还有 {remaining / 3600:.1f} 小时'
                      f'(计划 {datetime.datetime.fromtimestamp(deadline):%m-%d %H:%M})...',
                      flush=True)
        print('[resume_run] 休眠结束, 开始执行 ...', flush=True)

    _cleanup_zombie_workers()

    # 先对已有 data txt 做密度减半(只留 x、y 均为偶数的点), 提前释放磁盘空间
    _quarter_data_txts()

    m = _load_826()

    # ---- 步骤 1/3: 一键流程(训练续跑 + 校准断点 + val/test 推理续跑) ----
    print('[resume_run] 步骤 1/3: 续跑 826_off.py 一键流程 ...', flush=True)
    one_click_args = m.build_parser().parse_args([])
    one_click_args.no_roi_debug = not args.keep_roi_debug
    if args.calibration_max_images > 0:
        one_click_args.calibration_max_images = args.calibration_max_images
    if args.max_test_images > 0:
        one_click_args.max_test_images = args.max_test_images
    m.run_one_click_pipeline(one_click_args)

    # ---- 步骤 2/3: train 集 real 过滤图(跳过已存在) ----
    print('[resume_run] 步骤 2/3: train 集 real 过滤图 (filter_train, 跳过已存在) ...',
          flush=True)
    import filter_train as ft
    ft.main([])

    # ---- 步骤 3/3: train 集 data TXT(跳过已存在) ----
    print('[resume_run] 步骤 3/3: train 集 data TXT '
          '(generate_train_data_txt, 跳过已存在) ...', flush=True)
    import generate_train_data_txt as g
    g.main([])

    # 对新生成的 train txt 再做一次密度减半(幂等), 保证 3 个 data 目录全部一致
    _quarter_data_txts()

    print('=' * 70, flush=True)
    print(f'[resume_run] 全部完成! 总用时 {(time.time() - t0) / 3600:.2f} 小时', flush=True)
    print('[resume_run] 后续: mymethodcomparison/run_new.py 与 OWT/train_owrt.py',
          flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
