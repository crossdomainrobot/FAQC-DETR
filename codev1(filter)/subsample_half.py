# -*- coding: utf-8 -*-
"""把 data txt 的逐像素点做「棋盘格均匀减半」：只保留 (x+y)%2 == parity 的点，原地原子覆盖。

只改文件的数据行数量，不改列格式、不改文件头（除了更新 final_black_pixel_count）。

用法:
    python subsample_half.py <目录>                # 处理目录下所有 .txt
    python subsample_half.py <单个文件.txt>         # 只处理一个文件（测试用）
    python subsample_half.py <目录> --parity 1      # 保留 (x+y) 为奇数的点
    python subsample_half.py <目录> --workers 16
    python subsample_half.py <目录> --max-files 100 # 只处理前 N 个（烟测）
"""
import argparse
import io
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np


def subsample_text(text: str, parity: int = 0) -> str:
    """保留 (x+y)%2 == parity 的像素行；若无任何点满足（极小孤立区域）则保留全部，避免整块被清空。"""
    lines = text.splitlines()
    header = []
    idx = 0
    n = len(lines)
    while idx < n and lines[idx].startswith("# "):
        header.append(lines[idx])
        idx += 1
    data_lines = lines[idx:]
    if not data_lines:
        return text  # 空数据文件，原样返回

    data = np.loadtxt(
        io.StringIO("\n".join(data_lines)),
        delimiter="\t",
        dtype=np.float64,
        ndmin=2,
    )
    x = data[:, 0].astype(np.int64)
    y = data[:, 1].astype(np.int64)
    keep = ((x + y) % 2) == parity
    if not keep.any():
        kept = data_lines
    else:
        kept = [ln for i, ln in enumerate(data_lines) if keep[i]]

    out_header = []
    for h in header:
        if h.startswith("# final_black_pixel_count="):
            out_header.append("# final_black_pixel_count=" + str(len(kept)))
        else:
            out_header.append(h)
    return "\n".join(out_header + kept) + "\n"


def subsample_quarter(text: str) -> str:
    """密度再减半：只保留 x、y 均为偶数的点位(棋盘格的 1/2、全网格的 1/4)。

    幂等：已满足条件的行全部保留，再次调用结果不变。若无任何点满足
    (极小孤立区域)则保留全部，避免整块被清空。文件头只更新
    final_black_pixel_count，其余不变。
    """
    lines = text.splitlines()
    header = []
    idx = 0
    n = len(lines)
    while idx < n and lines[idx].startswith("# "):
        header.append(lines[idx])
        idx += 1
    data_lines = lines[idx:]
    if not data_lines:
        return text  # 空数据文件，原样返回

    data = np.loadtxt(
        io.StringIO("\n".join(data_lines)),
        delimiter="\t",
        dtype=np.float64,
        ndmin=2,
    )
    x = data[:, 0].astype(np.int64)
    y = data[:, 1].astype(np.int64)
    keep = ((x % 2) == 0) & ((y % 2) == 0)
    if not keep.any():
        kept = data_lines
    else:
        kept = [ln for i, ln in enumerate(data_lines) if keep[i]]

    out_header = []
    for h in header:
        if h.startswith("# final_black_pixel_count="):
            out_header.append("# final_black_pixel_count=" + str(len(kept)))
        else:
            out_header.append(h)
    return "\n".join(out_header + kept) + "\n"


def process_file(path: Path, parity: int) -> tuple[str, int, int]:
    text = path.read_text(encoding="utf-8")
    before = text.count("\n")
    new_text = subsample_text(text, parity)
    if new_text != text:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(new_text, encoding="utf-8", newline="\n")
        os.replace(tmp, path)
    after = new_text.count("\n")
    return (path.name, before, after)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="data txt 棋盘格均匀减半")
    ap.add_argument("target", help="目录或单个 .txt 文件")
    ap.add_argument("--parity", type=int, default=0, help="保留 (x+y)%2==parity 的点，默认 0")
    ap.add_argument("--workers", type=int, default=0, help="0=自动")
    ap.add_argument("--max-files", type=int, default=0, help="只处理前 N 个文件（烟测用）")
    ap.add_argument("--progress-interval", type=float, default=5.0)
    args = ap.parse_args(argv)

    target = Path(args.target)
    if target.is_file():
        files = [target]
    else:
        files = sorted(target.rglob("*.txt"))
    if args.max_files > 0:
        files = files[: args.max_files]
    total = len(files)
    if total == 0:
        print("没有找到 .txt 文件", file=sys.stderr)
        return 1

    print(f"[稀疏减半] 目标={target} 文件数={total:,} parity={args.parity}", flush=True)

    workers = args.workers or min(32, (os.cpu_count() or 4) * 2)
    started = time.perf_counter()
    done = 0
    last = started

    if workers <= 1 or total <= 1:
        for p in files:
            name, before, after = process_file(p, args.parity)
            done += 1
            now = time.perf_counter()
            if done == total or now - last >= args.progress_interval:
                print(f"  {done}/{total}  {name}: {before}->{after} 行", flush=True)
                last = now
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(process_file, p, args.parity): p for p in files}
            for fut in as_completed(futs):
                _name, _before, _after = fut.result()
                done += 1
                now = time.perf_counter()
                if done == total or now - last >= args.progress_interval:
                    print(f"  {done}/{total} ({100.0 * done / total:.1f}%)", flush=True)
                    last = now

    elapsed = time.perf_counter() - started
    print(
        f"[完成] 处理 {done:,} 个文件，耗时 {elapsed:.1f}s，平均 "
        f"{done / max(elapsed, 1e-9):.1f} 个/s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
