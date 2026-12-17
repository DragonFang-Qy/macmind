# 阶段 1：原理（minGPT）

> 配套 `004_执行路线图.md`（目录与打卡）与 `002_个人手搓小模型路线规划_M1Pro.md`（本阶段学什么、过关线）。
> 实测数据回填 `003_实测记录表.md`。本文件按小节对应 004 的步骤编号，小节体例统一为：目标 / 操作记录 / 结论 / 坑与备注 / 数据回填。

## 1.1 获取 minGPT 源码 + CPU 跑通玩具配置（2026-12-17 完成）

### 目标

获取 minGPT 源码作为只读精读基准；把官方玩具配置（排序任务）在 CPU 上跑通，确认 loss 正常下降，为后续逐行精读建立可运行的锚点。

### 操作记录

1. **源码获取**：`git clone --depth 1` 走 GitHub 直连 5 分钟连接超时（`Connection timed out after 300032 ms`），改用 `codeload.github.com` 下载 zip（5.5 秒 / 147KB）解压到 `references/minGPT`。源码约 2023 年停更版本，核心 `model.py` 310 行（含 `CausalSelfAttention` / `Block` / `GPT` / `NewGELU`）。
2. **只读基准**：`references/minGPT/` 源码纳入本项目版本管理（仅作精读对照、不在其上改动）；脚本仅在运行前把该目录临时插入 `sys.path`，不改 `pyproject.toml`。
3. **玩具配置**：官方 `demo.ipynb` 用 `gpt-nano`（n_layer=3 / n_head=3 / n_embd=48）+ 排序任务（长度 6 的整数序列升序排列），2000 iters。改写为脚本 [script/phase1/1.1_mingpt_toy.py](../../script/phase1/1.1_mingpt_toy.py)，显式 `device='cpu'`、`num_workers=0`（阶段 0 实测 macOS 多 worker 极慢）、`set_seed(3407)`，配置集中在顶部常量。
4. **运行命令**：`uv run python script/phase1/1.1_mingpt_toy.py`。

### 结果

每 200 iter 采样一次 loss：

| iter | 0 | 200 | 400 | 600 | 800 | 1000 | 1200 | 1400 | 1600 | 1800 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train loss | 1.09518 | 0.05014 | 0.01972 | 0.01799 | 0.00728 | 0.00371 | 0.00168 | 0.00257 | 0.00154 | 0.00789 |

首步 1.09518 → 末步 0.00789，下降 1.08729；模型参数量 0.09M，设备 `cpu`。

### 结论

玩具配置 CPU 跑通，loss 从 1.10 量级降到 0.008 量级，说明 `gpt-nano` 能学会把 6 个 0–2 的整数排序，前向、反向、优化器更新链路正常。004 步骤 1.1 完成。

### 坑与备注

- **GitHub 直连慢**：`git clone` 5 分钟连接超时（同期 `curl github.com` 15 秒仅收到约 288KB），`codeload` 下载 zip 秒级完成；后续阶段拉大仓库（阶段 2/3）优先考虑 codeload 或镜像，不硬等 git 协议。
- **pin_memory 警告**：minGPT 的 `Trainer` 硬编码 `pin_memory=True`，本机检测到 MPS 后打印 `UserWarning: 'pin_memory' argument is set as true but not supported on MPS now`，但 `device` 已显式锁 `cpu`，训练不受影响；第三方源码保持只读不改，此处留痕即可（阶段 0 已实测 pin_memory 对 MPS 无收益）。
- **loss 小幅回升**：iter 1600→1800 从 0.00154 升到 0.00789，是排序任务按 batch 采样的难度波动（不同 batch 里重复数字多少不同），整体趋势明确下降，不影响结论。

### 数据回填

1.1 不触发实测（004 该行「触发实测」为 `—`），003 无需回填。
