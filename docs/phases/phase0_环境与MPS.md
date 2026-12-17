# 阶段 0：环境 + MPS 验证

> 配套 `004_执行路线图.md`（目录与打卡）与 `002_个人手搓小模型路线规划_M1Pro.md`（本阶段学什么、过关线）。
> 实测数据回填 `003_实测记录表.md`。本文件按小节对应 004 的步骤编号，小节体例统一为：目标 / 操作记录 / 结论 / 坑与备注 / 数据回填。

## 0.1 项目环境搭建（2026-12-16 完成）

### 目标

建项目 uv 虚拟环境，安装 macOS arm64 版 PyTorch，Python 版本与依赖锁定可复现。

### 操作记录

1. `uv init --name macmind` 初始化项目，生成：`pyproject.toml`、`README.md`、`src/`。
2. Python 版本选型（调研结论，均有出处）：
   - PyTorch 官方支持 Python 3.10–3.14（macOS 安装页）；
   - Python 3.15 已发布（2026-10-09），但 PyTorch 2.15 才开始提供 3.15 wheel，周边 ML 库（如 vLLM）明确不支持 3.15，现阶段对 ML 项目太新；
   - 社区参考项目实测声明：MiniMind `==3.10.16`、nanochat `.python-version=3.10`、clean-llm `requires-python>=3.10`，nanoGPT / Lyra / Baby-Llama2-Chinese 未写明——整个社区趴在 3.10 档；
   - 3.10 已于 2026-10 EOL，新项目不宜起头；故定 **3.12**：社区约束全部满足、维护期到 2028-10、生态最成熟。3.14 留作环境走通后再专门踩坑。
3. `uv python pin 3.12` → `.python-version` = `3.12`（实际解析到 pyenv 的 `3.12.8` 解释器）。
4. `uv add torch` → 装入 `.venv`，版本 **torch 2.15.0**，同步写入 `pyproject.toml` 与 `uv.lock`。

### 结论

环境就绪：Python 3.12.8、torch 2.15.0、numpy 2.5.5，依赖由 `uv.lock` 锁定可复现。

## 0.2 MPS 可用性验证（2026-12-16 完成）

### 目标

验证 `torch.backends.mps.is_available()` 为 `True`，且 MPS 设备上能实际执行计算。

### 操作记录

脚本：[script/phase0/0.2_mps_check.py](../../script/phase0/0.2_mps_check.py)，命令 `uv run python script/phase0/0.2_mps_check.py`。

实际输出：

```text
torch: 2.15.0
mps available: True
mps built: True
matmul on mps ok, mean = -0.2821294069290161
```

### 结论

MPS 后端可用且可计算：`is_available()` 与 `is_built()` 均为 `True`，3×3 矩阵乘法在 MPS 设备上执行成功。004 决策分支 D1 的入口条件（fp32 可跑通）成立，后续按「先 fp32 跑通、再试半精度」推进。

## 0.3 矩阵乘法 CPU vs MPS 耗时对比（2026-12-16 完成）

### 目标

测出矩阵乘法在 CPU 与 MPS 上的耗时差异，为后续训练吞吐实测打底。

### 操作记录

脚本：[script/phase0/0.3_matmul_bench.py](../../script/phase0/0.3_matmul_bench.py)，命令 `uv run python script/phase0/0.3_matmul_bench.py`。
配置：方阵边长 512 / 1024 / 2048 / 4096，fp32，预热 5 次，每档测量 30 次取中位数；MPS 每次计时前后调用 `torch.mps.synchronize()` 等待异步内核结束。

### 结果

| 规模 | CPU 中位(ms) | MPS 中位(ms) | MPS 加速比 |
|---|---:|---:|---:|
| 512×512 | 0.124 | 0.504 | 0.25× |
| 1024×1024 | 1.179 | 0.892 | 1.32× |
| 2048×2048 | 10.468 | 4.203 | 2.49× |
| 4096×4096 | 84.070 | 32.092 | 2.62× |

升级复测（2026-12-17，macOS 27.3）：

| 规模 | CPU 中位(ms) | MPS 中位(ms) | MPS 加速比 |
|---|---:|---:|---:|
| 512×512 | 0.129 | 0.550 | 0.23× |
| 1024×1024 | 1.205 | 0.886 | 1.36× |
| 2048×2048 | 10.110 | 4.630 | 2.18× |
| 4096×4096 | 84.034 | 36.981 | 2.27× |

### 结论

512 时 MPS 因内核启动开销反而比 CPU 慢约 4 倍；1024 起反超，2048 以上稳定在约 2.2–2.6× 加速（macOS 27.3 复测略低于旧系统的 2.5–2.6×）。这提示小矩阵配置未必吃到 MPS 红利，但本数据是裸矩阵乘法、不代表训练态吞吐（tok/s）；训练吞吐待阶段 3 实测后回填 003 的 V2。

训练态吞吐预览（2026-12-17，macOS 27.3）：简化模型（embedding mean-pool + 两层 Linear + 交叉熵，8×256 token/step）完整训练步 MPS 约 142 万 tok/s、CPU 约 75 万 tok/s，加速比 1.91×——为量级参考而非真 transformer，真值仍待阶段 3。

## 0.4 自检：CUDA → MPS 迁移要改哪些地方、哪些易踩坑

验证环境：torch 2.15.0 / Python 3.12.8 / macOS 14.1.1（23B81），2026-12-16 实机跑通。除注明「官方文档」「社区经验」外，均为本机实测。
脚本：[script/phase0/0.4_mps_migration_check.py](../../script/phase0/0.4_mps_migration_check.py)，命令 `uv run python script/phase0/0.4_mps_migration_check.py`；崩溃边界项由脚本内子进程隔离复现，不会把主进程带崩。
升级复测：2026-12-17 升级到 macOS 27.3（26C62）后重跑同一脚本，两处结论翻新——反向崩溃消失（见〈重大实测坑〉小节的解决记录）、torch.compile 转为可用（见〈算子覆盖差异〉）；其余各项复测结论不变。

### device 字符串与可用性检查

- 检查链：`torch.backends.mps.is_built()`（编译是否含 MPS）→ `torch.backends.mps.is_available()`（当前系统/硬件是否可用）；本机两者均 True（见 0.2）。【官方文档 + 实测】
- 用法：`device = torch.device("mps")`，张量与模型统一 `.to(device)`，建张量直接给 `device="mps"`。**没有 `cuda:0` 这种索引，就一个 `"mps"`**。【官方文档】
- 设备选择分支必须显式加 MPS（`cuda` → `mps` → `cpu`），别只写 `cuda if is_available() else cpu`。【官方文档】
- 模型、输入、标签都要搬到同一 device，别只搬模型。【官方文档】

### 算子覆盖差异

- `float64` / `complex128` 不支持（Metal Shading Language 无 double 类型）：本机 `torch.ones(3, dtype=torch.float64, device="mps")` 抛 `TypeError`，且 `PYTORCH_ENABLE_MPS_FALLBACK=1` 对它无效；真需要双精度的计算只能留 CPU。【官方文档 + 实测】
- 未实现算子：`PYTORCH_ENABLE_MPS_FALLBACK=1` 可让它们回退 CPU。本机实测 `torch.linalg.eig` 不开 fallback 报 `NotImplementedError`、开了能跑（结果仍回 mps，并伴随官方 UserWarning）；`qr`/`fft`/`bincount` 本机 MPS 直接可用。【实测】回退有实打实的开销：64×64 张量上 `eig` 走 fallback 单次约 1.5–1.6 ms（稳定），原生 MPS 算子 0.03–0.15 ms/次（波动），倍数 9–58 倍只作量级参考；其中约 0.6–0.7 ms 是 CPU 端计算本身——训练前先确认没有高频算子触发回退。【实测】
- `torch.compile`：macOS 14.1.1 上编译即失败（matmul+relu 小模型抛 `InductorError: RuntimeError: Caught an unknown exception!`，verbose 下无更深栈）；升级 macOS 27.3 后同一模型编译+前向成功（约 7s，fp32），compile 后 backward 也正常。但 toy 模型上无加速：eager 0.565 vs compiled 0.602 ms/step（含反向+optimizer，加速比 0.94）——小图上编译开销大于收益，真实收益待阶段 3 大图实测。自定义 CUDA 扩展 / Triton kernel 仍不能直接迁移。【实测 + 社区经验】
- CPU↔MPS 前向数值对齐：同一 64×64 矩阵乘，CPU 与 MPS 结果 `max diff = 0.0`，前向数值可信。【实测】

### 半精度行为

- autocast 可用：`torch.amp.is_autocast_available('mps')` = True；`torch.autocast(device_type='mps', dtype=torch.float16/bfloat16)` 可进入；`torch.amp.GradScaler('mps')` 能构造且 `is_enabled()` = True。【实测】
- 低精度算子：bf16 矩阵乘、fp8（`torch.float8_e4m3fn` + `F.scaled_mm`）本机 MPS 均能跑通（fp8 为 2.15 新增，偏推理/解码）。【实测 + 官方 release blog】
- 注意：fp16/bf16 的**训练**在本机仍受下文〈重大实测坑〉小节所述的反向崩溃限制，与精度本身无关。

### 数据加载侧注意点

- `pin_memory=True` 对 MPS 无收益：MPS 下 DataLoader 会直接打印官方警告 `'pin_memory' argument is set as true but not supported on MPS now`；两次实测稳态在 12.2–17.1 ms/epoch 区间波动、方向不一致，无稳定收益，保持 False。【实测 + 官方运行时警告】
- `num_workers>0` 在 macOS 上反而大幅变慢：内存合成数据集（2000×256，batch 64）实测 `num_workers=0` 约 12.4 ms/epoch、`num_workers=2` 约 1000 ms/epoch（约 80 倍；首轮另含约 1s 的 worker 启动）；真实磁盘数据集复测（1000 个 64KB `.pt` 文件）同样成立：`num_workers=0` 稳态约 150 ms/epoch、`num_workers=2` 约 11.5 s/epoch，慢约 76 倍——证实不是内存数据集特有。开销来自 worker 进程复制数据与每 epoch 的进程间序列化传输；macOS 上 DataLoader 多 worker 加载小文件就是慢，阶段 3 也建议 `num_workers=0` 起步。【实测】
- batch 用 `.to(device, non_blocking=True)`；模型只在循环外搬一次，别每个 batch 搬。【社区经验】
- 取 `loss.item()` / 计时前调 `torch.mps.synchronize()` 等内核结束，否则读数不准（0.3 已这么做）。【实测 + 官方文档】

### 缓存与内存

- `torch.mps.synchronize()`、`torch.mps.empty_cache()` 存在；但 **`torch.mps.clear_graph_cache()` 在本机 2.15.0 不存在**（社区资料称 2.13+ 有，与本机不符，以实测为准）。【实测】
- 统一内存与系统共享、无独立显存；变长输入易缓存膨胀。`PYTORCH_MPS_HIGH_WATERMARK_RATIO` 可调水位，调高会吃 swap。【社区经验，未实测】

### 重大实测坑：MPS 上 batch 训练的反向传播崩溃（macOS 14.1.1 特有，升级后已解决）

这是本次自检最重要的发现；macOS 升级后已解决，记录保留作环境排查参考。

- **现象（macOS 14.1.1 时）**：`nn.Linear(8,4).to('mps')` 的**前向**即触发 Objective-C 异常 `NSInvalidArgumentException: -[MPSNDArray initWithBuffer:offset:descriptor:]: unrecognized selector`，进程退出码 134（SIGABRT）；异常发生在 Metal/Objective-C 层，Python 的 `try/except` 拦不住。
- **缩小边界**：换成手写 `x @ W + b` 前向正常，但 `loss.backward()` 在同一位置崩溃（逐步定位：前向 OK、算 loss OK、backward 崩）。逐元素反向 `(x*x).sum().backward()` 正常、`add` 反向正常、**单行 GEMV**（`1×8 @ 8×4`）反向正常；**batch>1（16×8 @ 8×4）的 matmul 反向必崩**；`PYTORCH_ENABLE_MPS_FALLBACK=1` 救不回来；CPU 上同样的手写线性层前向+反向完全正常。
- **排除数据布局**：把权重 `.contiguous()` 化后 `nn.Linear` 仍崩，问题在 linear/matmul 反向的 MPS 实现与系统版本的匹配，不是非连续权重。
- **根因（已验证）**：官方文档要求 macOS 15.0+ 才能用 MPS，当时本机是 14.1.1。2026-12-17 升级到 macOS 27.3（26C62）后重跑 0.4 脚本：batch>1 matmul 反向、`nn.Linear` 前向全部正常——确认为系统版本不匹配，非 PyTorch 缺陷。
- **解决记录（2026-12-17，macOS 27.3）**：0.4 脚本全部项通过；`nn.Linear` fp32 完整训练步（forward+backward+step）与 autocast fp16 + GradScaler 完整训练步均跑通。
- **结论与影响（更新）**：
  - 当前机器 **MPS batch 训练可用**，阶段 3 可按原计划评估 MPS 训练；0.3 的裸 matmul 前向加速（约 2.5×）可作参考，训练态吞吐（tok/s）仍待实测回填。
  - 升级同时翻新了 torch.compile：编译+前向成功（见〈算子覆盖差异〉）。
  - 历史坑保留：若在新机器或旧系统上遇到 `NSInvalidArgumentException: initWithBuffer:offset:descriptor:` 崩溃，先核对 macOS 版本是否满足官方要求。

## 0.5 阶段完成打卡（git 节点 N1）

待做。产出物：环境脚本 + 0.4 自检答案；确认后提交 git 节点 N1，并回写 004 打卡与进度速览。
