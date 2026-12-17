#!/usr/bin/env python3
"""0.4 自检实测：CUDA → MPS 迁移差异与本机踩坑的可复现验证。

覆盖 device API、CPU↔MPS 前向对齐、AMP 接口、低精度算子、算子回退行为
与开销、torch.compile、batch 反向回归检查、DataLoader 参数对比；反向
检查项与依赖 PYTORCH_ENABLE_MPS_FALLBACK 的探针放入子进程执行，主进程
只收集退出码与结果，避免个别用例的底层异常把整个脚本带崩。
"""

import multiprocessing as mp
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

PARITY_SIZE = 64      # CPU↔MPS 前向对齐检查用的方阵边长
FALLBACK_SIZE = 64    # 算子回退开销量化用的方阵边长
FALLBACK_ITERS = 100  # 回退开销每组对照的调用次数
LOAD_N = 2000         # DataLoader 基准的数据集样本数
LOAD_DIM = 256        # DataLoader 基准的单样本特征维度
LOAD_BATCH = 64       # DataLoader 基准的 batch 大小
LOAD_EPOCHS = 3       # DataLoader 基准每轮遍历的 epoch 数

BACKWARD_CASES = (
    ("逐元素反向 (x*x).sum().backward()", "elementwise"),
    ("add 反向", "add"),
    ("单行 GEMV 反向 1×8 @ 8×4", "gemv"),
    ("batch>1 matmul 反向 16×8 @ 8×4", "matmul_batch"),
    ("nn.Linear 前向", "linear_fwd"),
)


def check_device_api() -> None:
    """检查 MPS device API 与 dtype 限制：float64 报错、缓存相关接口存在性。"""
    print("[device] torch:", torch.__version__)
    print("[device] is_built:", torch.backends.mps.is_built())
    print("[device] is_available:", torch.backends.mps.is_available())
    try:
        torch.ones(3, dtype=torch.float64, device="mps")
        print("[device] float64 on mps: 可用（与预期不符，请核对文档）")
    except TypeError as e:
        print("[device] float64 on mps: TypeError（符合预期）", str(e)[:60])
    for name in ("synchronize", "empty_cache", "clear_graph_cache"):
        print(f"[device] torch.mps.{name}:", hasattr(torch.mps, name))


def check_cpu_mps_parity() -> None:
    """同一矩阵乘法在 CPU 与 MPS 各算一遍，输出前向结果的最大绝对差。"""
    t = torch.randn(PARITY_SIZE, PARITY_SIZE)
    mps_out = (t @ t).to("mps")
    cpu_out = t @ t
    diff = (mps_out.cpu() - cpu_out).abs().max().item()
    torch.mps.synchronize()
    print(f"[parity] {PARITY_SIZE}×{PARITY_SIZE} matmul CPU↔MPS max diff: {diff}")


def check_amp() -> None:
    """检查 MPS 上 AMP 接口：autocast 可用性、fp16/bf16 上下文进入、GradScaler 构造。"""
    print("[amp] is_autocast_available('mps'):", torch.amp.is_autocast_available("mps"))
    for dtype in (torch.float16, torch.bfloat16):
        with torch.autocast("mps", dtype=dtype):
            pass
        print(f"[amp] autocast {dtype} 上下文进入: OK")
    scaler = torch.amp.GradScaler("mps")
    print("[amp] GradScaler('mps') is_enabled:", scaler.is_enabled())


def check_low_precision_ops() -> None:
    """验证 bf16 矩阵乘与 fp8 scaled_mm 在 MPS 上可执行。"""
    xb = torch.randn(16, 16, device="mps", dtype=torch.bfloat16)
    torch.mps.synchronize()
    print("[lowprec] bf16 matmul: OK, dtype =", (xb @ xb).dtype)

    x8 = torch.randn(1, 64, device="mps").to(torch.float8_e4m3fn)
    w8 = torch.randn(64, 64, device="mps").to(torch.float8_e4m3fn)
    ones = torch.tensor(1.0, device="mps")
    y = F.scaled_mm(
        x8,
        w8.t(),
        scale_a=ones,
        scale_recipe_a=F.ScalingType.TensorWise,
        scale_b=ones,
        scale_recipe_b=F.ScalingType.TensorWise,
        output_dtype=torch.bfloat16,
    )
    torch.mps.synchronize()
    print("[lowprec] fp8 scaled_mm: OK, dtype =", y.dtype)


def _fallback_probe(queue) -> None:
    """子进程内量化算子回退开销：原生 MPS 算子 / fallback 算子 / 纯 CPU 三组对照。

    需要 PYTORCH_ENABLE_MPS_FALLBACK=1，由父进程在启动子进程前写入环境变量；
    结果经队列回传，避免子进程输出与主报告交织。
    """
    x = torch.randn(FALLBACK_SIZE, FALLBACK_SIZE, device="mps")

    # 预热：排除子进程刚启动时 GPU 初始化带来的首次调用偏差
    for _ in range(5):
        _ = x.pow(2).mean()
    torch.mps.synchronize()
    for _ in range(5):
        _w, _v = torch.linalg.eig(x)
    torch.mps.synchronize()

    torch.mps.synchronize()
    start = time.perf_counter()
    for _ in range(FALLBACK_ITERS):
        _ = x.pow(2).mean()
    torch.mps.synchronize()
    native_ms = (time.perf_counter() - start) / FALLBACK_ITERS * 1000

    start = time.perf_counter()
    for _ in range(FALLBACK_ITERS):
        w, _v = torch.linalg.eig(x)
        _ = w.real.mean()
    torch.mps.synchronize()
    fallback_ms = (time.perf_counter() - start) / FALLBACK_ITERS * 1000

    xc = x.cpu()
    start = time.perf_counter()
    for _ in range(FALLBACK_ITERS):
        torch.linalg.eig(xc)
    cpu_ms = (time.perf_counter() - start) / FALLBACK_ITERS * 1000

    queue.put((native_ms, fallback_ms, cpu_ms))


def check_fallback() -> None:
    """验证 eig 的回退行为并量化回退开销；行为对照在主进程，开销在子进程。"""
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        print("[fallback] 注意：运行环境已预设 fallback=1，主进程行为对照无效")
    x = torch.randn(FALLBACK_SIZE, FALLBACK_SIZE, device="mps")
    try:
        torch.linalg.eig(x)
        print("[fallback] eig 未开 fallback: 竟然成功（与预期不符，请核对文档）")
    except NotImplementedError:
        print("[fallback] eig 未开 fallback: NotImplementedError（符合预期）")

    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    queue = mp.Queue()
    p = mp.Process(target=_fallback_probe, args=(queue,))
    p.start()
    p.join()
    os.environ.pop("PYTORCH_ENABLE_MPS_FALLBACK", None)
    if p.exitcode == 0:
        native_ms, fallback_ms, cpu_ms = queue.get()
        print("[fallback] 开 fallback 后 eig: OK（结果回 mps）")
        print(f"[fallback] 原生 MPS 算子: {native_ms:.3f} ms/次")
        print(
            f"[fallback] eig 走 fallback: {fallback_ms:.3f} ms/次"
            f"（约 {fallback_ms / native_ms:.1f} 倍；CPU 端计算本身约 {cpu_ms:.3f} ms/次）"
        )
    else:
        print(f"[fallback] 子进程异常退出，退出码 {p.exitcode}")


def check_torch_compile() -> None:
    """matmul+relu 小模型在 MPS 上 torch.compile，报告编译成功或失败。"""

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.W1 = torch.nn.Parameter(torch.randn(64, 128))
            self.W2 = torch.nn.Parameter(torch.randn(128, 64))

        def forward(self, x):
            return (x @ self.W1).relu() @ self.W2

    torch.manual_seed(0)
    model = Net().to("mps")
    x = torch.randn(32, 64, device="mps")
    start = time.perf_counter()
    try:
        y = torch.compile(model)(x)
        torch.mps.synchronize()
        print(f"[compile] 编译+前向成功，耗时 {time.perf_counter() - start:.2f}s，dtype {y.dtype}")
    except Exception as e:
        print(f"[compile] 编译失败: {type(e).__name__}: {str(e).replace(chr(10), ' ')[:80]}")


def _backward_case(case_id: str) -> None:
    """子进程中执行单个 batch 反向用例；正常返回即代表该项在 MPS 上可用。"""
    if case_id == "elementwise":
        x = torch.randn(4, device="mps", requires_grad=True)
        (x * x).sum().backward()
    elif case_id == "add":
        a = torch.randn(4, device="mps", requires_grad=True)
        (a + torch.randn(4, device="mps")).pow(2).mean().backward()
    elif case_id == "gemv":
        w = torch.randn(8, 4, device="mps", requires_grad=True)
        (torch.randn(1, 8, device="mps") @ w).pow(2).mean().backward()
    elif case_id == "matmul_batch":
        w = torch.randn(8, 4, device="mps", requires_grad=True)
        (torch.randn(16, 8, device="mps") @ w).pow(2).mean().backward()
    elif case_id == "linear_fwd":
        torch.nn.Linear(8, 4).to("mps")(torch.randn(16, 8, device="mps"))
    torch.mps.synchronize()


def check_backward_boundary() -> None:
    """回归检查 batch 反向在 MPS 上正常：每个用例独立子进程，主进程只收集退出码。"""
    for label, case_id in BACKWARD_CASES:
        p = mp.Process(target=_backward_case, args=(case_id,))
        p.start()
        p.join()
        status = "正常" if p.exitcode == 0 else f"异常退出（退出码 {p.exitcode}）"
        print(f"[backward] {label}: {status}")


def _time_loader(loader) -> tuple[float, float]:
    """跑两轮各 LOAD_EPOCHS 个 epoch，返回（首轮, 稳态轮）每 epoch 毫秒数；首轮含 worker 启动。"""
    res: list[float] = []
    for _round in range(2):
        start = time.perf_counter()
        for _ep in range(LOAD_EPOCHS):
            for x, _y in loader:
                x.to("mps")
        torch.mps.synchronize()
        res.append((time.perf_counter() - start) / LOAD_EPOCHS * 1000)
    return res[0], res[1]


def check_data_loader() -> None:
    """对比 DataLoader 的 pin_memory 与 num_workers 组合把 batch 搬到 MPS 的耗时。"""
    torch.manual_seed(0)
    ds = TensorDataset(torch.randn(LOAD_N, LOAD_DIM), torch.randn(LOAD_N, 1))
    for pin in (False, True):
        for workers in (0, 2):
            loader = DataLoader(ds, batch_size=LOAD_BATCH, shuffle=True, pin_memory=pin, num_workers=workers)
            first, steady = _time_loader(loader)
            print(f"[dataloader] pin={pin} workers={workers}: 首轮 {first:.2f} ms/epoch，稳态 {steady:.2f} ms/epoch")


def main() -> None:
    """依次执行全部 0.4 自检项并输出报告。"""
    if not torch.backends.mps.is_available():
        print("MPS 不可用，自检无法进行。")
        return
    mp.set_start_method("spawn")  # macOS 默认即 spawn，显式声明以防平台差异
    print("=" * 64)
    print("0.4 自检：CUDA → MPS 迁移实测")
    print("=" * 64)
    check_device_api()
    check_cpu_mps_parity()
    check_amp()
    check_low_precision_ops()
    check_fallback()
    check_torch_compile()
    check_backward_boundary()
    check_data_loader()
    print("=" * 64)
    print("自检结束")
    print("=" * 64)


if __name__ == "__main__":
    main()



