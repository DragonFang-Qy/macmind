#!/usr/bin/env python3
"""对比 CPU 与 MPS 上 fp32 矩阵乘法的单次中位耗时。

固定若干矩阵规模，每个规模先预热再重复迭代，输出各后端耗时中位数与加速比；
矩阵规模、迭代次数、预热次数由文件顶部常量控制，不用命令行参数。
"""

import statistics
import time

import torch

MATRIX_SIZES = (512, 1024, 2048, 4096)  # 方阵边长，覆盖小、中、大、超大四档
ITERATIONS = 30  # 每个规模每后端计时的迭代次数，取中位数抑制偶发抖动
WARMUP = 5       # 正式计时前的预热次数，排除首次初始化开销


def synchronize(device: str) -> None:
    """等待指定设备完成已排队的运算，避免 MPS 异步执行导致计时偏小。"""
    if device == "mps":
        torch.mps.synchronize()


def benchmark(device: str, size: int) -> float:
    """测量单个方阵规模在指定设备上的单次中位耗时，单位为毫秒。

    两个输入矩阵在计时外一次性生成并复用；每次计时前后都等待设备完成运算，
    确保 MPS 的异步内核执行时间被计入。CPU 的同步等待是空操作。
    """
    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)
    for _ in range(WARMUP):
        _ = a @ b
    synchronize(device)
    samples: list[float] = []
    for _ in range(ITERATIONS):
        start = time.perf_counter()
        _ = a @ b
        synchronize(device)
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples)


def print_report(rows: list[tuple[int, float, float]]) -> None:
    """输出各矩阵规模的 CPU、MPS 中位耗时与 MPS 相对加速比。"""
    print("=" * 64)
    print(f"矩阵乘法 CPU vs MPS（fp32；每规模测量 {ITERATIONS} 次取中位数，预热 {WARMUP} 次）")
    print("-" * 64)
    print(f"  {'规模':>10}  {'CPU 中位(ms)':>14}  {'MPS 中位(ms)':>14}  {'加速比':>8}")
    for size, cpu_ms, mps_ms in rows:
        label = f"{size}×{size}"
        speedup = cpu_ms / mps_ms if mps_ms else 0.0
        print(f"  {label:>10}  {cpu_ms:14.3f}  {mps_ms:14.3f}  {speedup:7.2f}×")
    print("=" * 64)


def main() -> None:
    """逐规模测量 CPU 与 MPS 的矩阵乘法中位耗时，并打印对比表。"""
    if not torch.backends.mps.is_available():
        print("MPS 不可用，无法进行 CPU vs MPS 对比。")
        return
    rows: list[tuple[int, float, float]] = []
    for size in MATRIX_SIZES:
        rows.append((size, benchmark("cpu", size), benchmark("mps", size)))
    print_report(rows)


if __name__ == "__main__":
    main()
