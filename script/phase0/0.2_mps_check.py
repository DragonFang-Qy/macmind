#!/usr/bin/env python3
"""验证 MPS 后端可用，并在 MPS 设备上实际完成一次矩阵乘法。

输出 torch 版本、MPS 编译与可用状态，以及 3×3 矩阵乘法的均值结果；
MPS 不可用时只输出状态，不尝试在 MPS 设备上创建张量。
"""

import torch


def main() -> None:
    """打印 MPS 环境状态，并在 MPS 可用时执行一次矩阵乘法。"""
    print("torch:", torch.__version__)
    print("mps available:", torch.backends.mps.is_available())
    print("mps built:", torch.backends.mps.is_built())
    if not torch.backends.mps.is_available():
        print("MPS 不可用，跳过 MPS 矩阵乘法。")
        return
    x = torch.randn(3, 3, device="mps")
    y = x @ x
    print("matmul on mps ok, mean =", y.mean().item())


if __name__ == "__main__":
    main()
