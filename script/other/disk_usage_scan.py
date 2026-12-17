#!/usr/bin/env python3
"""扫描磁盘目录占用，定位空间主要去向。

对根目录下的一级子目录做并发大小统计，输出：磁盘总/已用/可用容量、
各一级子目录占用排行、全局最大的若干文件。可重复执行，修改文件顶部
的 SCAN_ROOT 常量即可更换扫描目标，无需命令行参数。
"""

import heapq
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# 默认扫描用户主目录；要统计其他位置可改为如 Path("/Applications")
SCAN_ROOT = Path.home()
TOP_DIRS = 25      # 目录排行展示条数
TOP_FILES = 25     # 大文件排行展示条数
MAX_WORKERS = 8    # 并发扫描线程数
UNITS = ("B", "KB", "MB", "GB", "TB", "PB")


def human_size(num_bytes: float) -> str:
    """把字节数转换为带单位的可读字符串。"""
    size = float(num_bytes)
    for unit in UNITS:
        if size < 1024 or unit == UNITS[-1]:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} PB"


def scan_subtree(path: Path) -> tuple[int, list[tuple[int, str]]]:
    """统计单个目录的总大小，并收集其中最大的 TOP_FILES 个文件。

    使用 lstat 跳过符号链接指向的目标，权限不足的文件按 0 字节跳过。
    """
    total = 0
    heap: list[tuple[int, str]] = []  # (size, path) 小顶堆，满员后替换最小者
    for dirpath, _dirnames, filenames in os.walk(path, onerror=lambda e: None):
        for name in filenames:
            file_path = os.path.join(dirpath, name)
            try:
                size = os.lstat(file_path).st_size
            except OSError:
                continue
            total += size
            if len(heap) < TOP_FILES:
                heapq.heappush(heap, (size, file_path))
            elif size > heap[0][0]:
                heapq.heapreplace(heap, (size, file_path))
    return total, sorted(heap, reverse=True)


def scan_disk(root: Path) -> tuple[list[tuple[int, str]], list[tuple[int, str]], int]:
    """并发统计各一级子目录，返回目录排行、全局大文件排行与根目录散落文件字节数。

    已消失或无权限读取的子目录按 0 字节处理，不中断整体扫描。
    """
    subdirs: list[Path] = []
    loose_bytes = 0
    for entry in root.iterdir():
        try:
            if entry.is_symlink():
                continue
            if entry.is_dir():
                subdirs.append(entry)
            elif entry.is_file():
                loose_bytes += entry.lstat().st_size
        except OSError:
            continue

    def safe_scan(path: Path) -> tuple[int, list[tuple[int, str]]]:
        # 单个子目录扫描失败只影响该目录本身，按 0 字节计入
        try:
            return scan_subtree(path)
        except OSError:
            return 0, []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        results = list(pool.map(safe_scan, subdirs))

    dir_rows = sorted(
        ((size, str(path)) for (size, _files), path in zip(results, subdirs)),
        reverse=True,
    )
    all_files: list[tuple[int, str]] = []
    for _size, files in results:
        all_files.extend(files)
    top_files = heapq.nlargest(TOP_FILES, all_files)
    return dir_rows, top_files, loose_bytes


def print_report(
    root: Path,
    dir_rows: list[tuple[int, str]],
    top_files: list[tuple[int, str]],
    loose_bytes: int,
) -> None:
    """输出磁盘容量、一级子目录占用排行与大文件排行。"""
    usage = shutil.disk_usage(root)
    scanned = sum(size for size, _path in dir_rows) + loose_bytes
    print("=" * 70)
    print(
        f"磁盘容量（{root.stat().st_dev}）: "
        f"总 {human_size(usage.total)} | 已用 {human_size(usage.used)} "
        f"| 可用 {human_size(usage.free)}"
    )
    print(f"扫描根目录: {root}（本次统计 {human_size(scanned)}）")
    print("-" * 70)
    print(f"一级子目录占用排行（TOP {min(TOP_DIRS, len(dir_rows))}）:")
    for rank, (size, path) in enumerate(dir_rows[:TOP_DIRS], 1):
        pct = size / scanned * 100 if scanned else 0.0
        print(f"  {rank:>2}. {human_size(size):>12}  {pct:5.1f}%  {path}")
    print(f"根目录散落文件合计: {human_size(loose_bytes)}")
    print("-" * 70)
    print(f"最大文件排行（TOP {len(top_files)}）:")
    for rank, (size, path) in enumerate(top_files, 1):
        print(f"  {rank:>2}. {human_size(size):>12}          {path}")
    print("=" * 70)


def main() -> None:
    """执行扫描并打印磁盘占用报告。"""
    root = SCAN_ROOT
    if not root.is_dir():
        print(f"扫描根目录不存在或不可访问: {root}")
        return
    dir_rows, top_files, loose_bytes = scan_disk(root)
    print_report(root, dir_rows, top_files, loose_bytes)


if __name__ == "__main__":
    main()
