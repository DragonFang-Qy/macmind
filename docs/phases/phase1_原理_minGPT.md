# 阶段 1：原理（minGPT）

> 配套 `004_执行路线图.md`（目录与打卡）与 `002_个人手搓小模型路线规划_M1Pro.md`（本阶段学什么、过关线）。
> 实测数据回填 `003_实测记录表.md`。本文件按小节对应 004 的步骤编号，小节体例统一为：目标 / 操作记录 / 结果（有实测数据的小节才有）/ 结论 / 坑与备注 / 数据回填。

## 1.1 获取 minGPT 源码 + CPU 跑通玩具配置（2026-12-17 完成）

### 目标

获取 minGPT 源码作为只读精读基准；把官方玩具配置（排序任务）在 CPU 上跑通，确认 loss 正常下降，为后续逐行精读建立可运行的锚点。

### 操作记录

1. **源码获取**：`git clone --depth 1` 走 GitHub 直连 5 分钟连接超时（`Connection timed out after 300032 ms`），改用 `codeload.github.com` 下载 zip（5.5 秒 / 147KB）解压到 `references/minGPT`。源码为 zip 内文件修改时间 2023-01-09 的版本，核心 `model.py` 310 行（含 `CausalSelfAttention` / `Block` / `GPT` / `NewGELU`）。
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

## 1.2 逐行精读 model.py（2026-12-21 完成）

### 目标

逐行精读只读基准 `references/minGPT/mingpt/model.py`（310 行），按知识点拆解结构，产出结构笔记，为 1.3「不看原码手写 GPT block」打底。按源码出现顺序分段推进，四个类全部读完：`NewGELU`（21-27 行）、`CausalSelfAttention`（29-71 行）、`Block`（73-93 行）、`GPT`（95-310 行）；文档未规定读码顺序，分段只为逐段核对。

### 操作记录

精读 `NewGELU`（model.py:21-27）：

1. **类结构**：`NewGELU(nn.Module)` 只有 `forward`，无 `__init__`、无可学习参数，是无状态模块。
2. **数学公式**：实现 GELU 激活函数的 tanh 近似。精确 GELU 为 `x * Φ(x)`（Φ 为标准正态 CDF），代码用近似式 `0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))`，逐项对应：
   - `math.sqrt(2.0 / math.pi)` → √(2/π) ≈ 0.79788
   - `torch.pow(x, 3.0)` → x³，`0.044715 * ...` 为拟合系数
   - `0.5 * x * (1.0 + torch.tanh(...))` → 近似式主体
3. **数据源与流向**：`forward(x)` 的 `x` 来自 `Block.mlpf` 里 `m.c_fc(x)` 的输出（形状 `(B, T, 4*n_embd)`）；`NewGELU.forward` 对 `x` 逐元素计算，输出形状不变，直接作为 `m.c_proj` 的输入。不读写外部张量、无副作用。

精读 `CausalSelfAttention`（model.py:29-71）：

1. **初始化（36-50）**：`assert n_embd % n_head == 0` 保证每头维度 `hs = C // nh` 为整数；`c_attn = Linear(C, 3C)` 一次算出 q/k/v 三份投影（随后 `split` 切开）；`c_proj = Linear(C, C)` 把多头拼回的输出再投影；`attn_dropout` 作用在注意力权重上、`resid_dropout` 作用在输出投影上；`register_buffer("bias", tril(ones(block_size, block_size)).view(1,1,block_size,block_size))` 注册下三角 mask 为**不可训练但随模型保存/搬设备的常量**；存下 `n_head`、`n_embd`。
2. **forward 数据流（52-71），每步标注数据源与形状**：
   - 输入 `x` ← `Block.forward` 的 `ln_1(x)`，形状 `(B, T, C)`；
   - `self.c_attn(x)` → `(B, T, 3C)`，`split(C, dim=2)` → `q/k/v` 各 `(B, T, C)`；
   - 三个张量各自 `view(B,T,nh,hs).transpose(1,2)` → `(B, nh, T, hs)`，把「头」提到 batch 后一维以便并行；
   - `q @ k^T` → `(B, nh, T, T)`，乘 `1/sqrt(hs)` 缩放，得未归一化注意力分数；
   - `masked_fill(bias[:,:,:T,:T] == 0, -inf)`：把下三角之外的位置（未来 token）置为负无穷；
   - `softmax(dim=-1)` 沿 key 维归一化 → `attn_dropout` → 权重矩阵 `(B, nh, T, T)`；
   - `att @ v` → `(B, nh, T, hs)`；`transpose(1,2).contiguous().view(B,T,C)` 把各头拼回 `(B, T, C)`；
   - `c_proj` → `resid_dropout` → 输出 `(B, T, C)`，交回 `Block` 做残差相加。
3. **causal mask 三角形由来（对应 002 自检第 2 题）**：`torch.tril` 把方阵上三角（行号 < 列号）置 0、下三角置 1，语义是「第 i 个 token 只能看到 ≤ i 的位置」；`masked_fill(==0, -inf)` 后 softmax 把 `-inf` 变成概率 0，于是每个位置只能注意到自己和左侧，注意力矩阵呈下三角——这就是三角形 mask 的由来。注意 mask 取 `bias[:,:,:T,:T]` 按实际序列长度 T 切片，block_size 可大于 T。

精读 `Block`（model.py:73-93）：

1. **结构（76-88）**：两个残差子层——`ln_1` + `attn`（CausalSelfAttention）与 `ln_2` + `mlp`。MLP 用 `ModuleDict` 组织：`c_fc = Linear(C, 4C)` 升维 4 倍 → `act = NewGELU` → `c_proj = Linear(4C, C)` 降回 → `dropout`（用 `resid_pdrop`）；4 倍扩展是 Transformer FFN 的惯例（隐层 = 4×d_model）。`self.mlpf` 是一个 **lambda**（第 88 行），闭包引用 `m = self.mlp` 串起 MLP 前向，它不是 `nn.Module`、不占参数。
2. **forward 数据流（90-93），每步标注数据源与形状**：
   - 输入 `x` ← 上一层 Block 的输出（首层来自 GPT 的 embedding dropout），形状 `(B, T, C)`；
   - 第 91 行 `x = x + self.attn(self.ln_1(x))`：`ln_1` **只作用于喂给 attn 的那份拷贝**，attn 输出 `(B,T,C)` 与未归一化的原 `x` 相加（残差），写回 `x`；
   - 第 92 行 `x = x + self.mlpf(self.ln_2(x))`：`ln_2` 作用的是**第 91 行更新后的 x**，MLP 输出 `(B,T,C)` 再与该 `x` 相加，写回 `x`；
   - 返回 `x`，全程形状 `(B, T, C)` 不变；两个子层输出都经 `c_proj`/`attn` 的 `resid_dropout` 后才进残差相加。
3. **Pre-LN 判定（对应 002 自检第 3 题）**：本类写法是 `x + sublayer(ln(x))`——LayerNorm 在残差分支内、子层**之前**，即 **Pre-LN**（GPT-2 风格）。对照 Post-LN（原始 Transformer 2017 / GPT-1 风格）为 `ln(x + sublayer(x))`，norm 作用于残差相加之后的主干。差异与后果：
   - Pre-LN：残差主干 `x` 上没有任何 norm，梯度可沿主干无阻碍直通底层，训练稳、对学习率不敏感；代价是主干表示的「尺度」不被约束，所以 GPT 在**全部 Block 之后补了一个最终 LayerNorm（`ln_f`，见 GPT 类）兜底归一化**；
   - Post-LN：主干每层都被 norm，表达更强但梯度要穿过 norm 层，深了不稳，通常必须配学习率 warmup。

精读 `GPT` 类（model.py:95-310）——按源码行序覆盖 get_default_config / __init__ / _init_weights / from_pretrained / configure_optimizers / forward / generate 七个方法：

1. **get_default_config（98-113）**：返回自定义 `CfgNode`（来自 `mingpt/utils.py`，不在本文件）。两种互斥的配参方式：给 `model_type` 查表，或手填 `(n_layer, n_head, n_embd)`；`vocab_size`、`block_size` 必须外部填；三个 dropout 默认 0.1。
2. **__init__（115-161），每步标注数据源与效果**：
   - 输入 `config` ← 调用方构造（1.1 脚本顶部常量），先断言 `vocab_size`/`block_size` 已填；
   - 第 121-123 行 `assert type_given ^ params_given`：两种配参方式**恰好给一种**（XOR），防止二义；
   - 第 124-142 行 model_type 查表 `merge_from_dict`：表内有 openai-gpt / gpt2 全系 / gopher-44m / gpt-mini / micro / nano（1.1 玩具用的 `gpt-nano` = 3 层 3 头 48 维即出自此表），把查到的 `n_layer/n_head/n_embd` 合入 config；
   - 第 144-151 行组网：`transformer = ModuleDict{ wte(vocab×C 词嵌入), wpe(block_size×C 位置嵌入), drop(embd_pdrop), h(n_layer 个 Block), ln_f }` + `lm_head = Linear(C, vocab, bias=False)`；
   - 第 154 行 `self.apply(self._init_weights)` 递归初始化全部子模块；第 155-157 行对名字以 `c_proj.weight` 结尾的参数**二次缩放**为 `std = 0.02/sqrt(2*n_layer)`（GPT-2 论文的残差投影缩放初始化）；
   - 第 160-161 行统计参数量并打印，口径只算 `transformer`，不含 `lm_head`。
3. **_init_weights（163-172）**：Linear 的 weight ~ N(0, 0.02²)、bias 置 0；Embedding 的 weight ~ N(0, 0.02²)；LayerNorm 的 weight=1、bias=0。它只是「单个模块怎么初始化」的模板，真正执行靠第 154 行的 `apply` 递归遍历。
4. **from_pretrained（174-213）**：把 HF `GPT2LMHeadModel` 的 GPT-2 权重搬进结构相同的 minGPT——
   - 入口（180-188）：只认 `gpt2/medium/large/xl` 四种（有 HF 权重可搬的），固定 `vocab_size=50257`、`block_size=1024`（OpenAI 规格）；`from transformers import GPT2LMHeadModel` 写在函数内（181 行），延迟导入避免没装 transformers 时整个模块 import 失败；
   - 搬运（189-213）：先用默认初始化造 minGPT 拿 `sd`，加载 HF 模型拿 `sd_hf`；key 列表过滤掉 `attn.masked_bias`（HF 版本差异多出的 buffer）；`transposed` 列表四个权重（`c_attn/c_proj/c_fc/mlp.c_proj`）来自 OpenAI 的 **Conv1D** 实现，其权重形状与 `nn.Linear` 相反，搬运时必须 `.t()` 转置；断言 key 数一致、逐 key 校验形状后 `copy_`。
5. **configure_optimizers（215-258）**：把全部参数分两桶再建 AdamW——
   - 分桶规则（228-242）：遍历 `named_modules()` × `named_parameters()` 拼全名 `fpn`；参数名以 `bias` 结尾 → `no_decay`；以 `weight` 结尾且宿主是白名单 `Linear` → `decay`；以 `weight` 结尾且宿主是黑名单 `LayerNorm`/`Embedding` → `no_decay`。递归遍历会让同一张量被父模块重复看到，`fpn` 全名唯一 + `set` 去重兜住；
   - 全覆盖校验（245-250）：`decay ∩ no_decay` 必须为空、`named_parameters() − (decay ∪ no_decay)` 必须为空，断言不满足即报错；
   - 出口（253-257）：两个 param group 进 `torch.optim.AdamW`，decay 组用 `train_config.weight_decay`，no_decay 组硬编码 0.0。
6. **forward（260-280），每步标注数据源与形状**：
   - 输入 `idx` ← 训练循环喂的 token id，形状 `(b, t)`；断言 `t <= block_size`（位置嵌入表的上限）；
   - `pos = arange(0, t).unsqueeze(0)` → `(1, t)`，查 `wpe` → `pos_emb (1, t, C)`；
   - `idx` 查 `wte` → `tok_emb (b, t, C)`；两者**广播相加** → `drop(embd_pdrop)` → `x (b, t, C)`；
   - `for block in transformer.h` 逐层过 n 个 Block → `ln_f` 兜底归一化 → `lm_head` → `logits (b, t, vocab)`；
   - `targets` 非空时：`F.cross_entropy(logits.view(-1, V), targets.view(-1), ignore_index=-1)`，把 `(b, t, V)` 摊平成 `(b·t, V)` 逐 token 算平均交叉熵；`ignore_index=-1` 表示 targets 中为 -1 的位置不计入 loss。返回 `(logits, loss)`。
7. **generate（282-310），每步标注数据源与效果**：
   - 入口 `idx (b, t)` ← 调用方给的种子序列；`@torch.no_grad()` 关梯度（282），docstring 提示配合 `model.eval()`；
   - 循环 `max_new_tokens` 次，每次产出一个新 token：
     - 上下文超长时取尾部 `idx[:, -block_size:]`（291，滑动窗口）；
     - 整段完整前向拿全部 logits（293，无 KV cache），只取最后一步 `logits[:, -1, :]`（295）；
     - 除以 `temperature`（295）：`<1` 分布变尖趋近贪心，`>1` 变平更多样；
     - `top_k` 非空时（297-299）：取第 k 大的值当阈值，低于它的 logits 置 `-Inf`，softmax 后概率归零；
     - `softmax` 归一化（301）→ `do_sample` 时 `multinomial` 随机采样（304），否则 `topk` 贪心取最大（306）；
     - `cat` 拼回序列（308）进入下一轮。
   - 对应 002「学什么」里的采样（temperature、top-k），也是阶段 3.7 调参要动的两个旋钮。

### 结论

`NewGELU` 是 GELU 的 tanh 近似实现：逐元素、无参数、无状态；用 tanh 近似替代精确 GELU 的 erf 实现，相比 ReLU 在负区间平滑过渡（不是硬截断）。在 minGPT 中仅用于 `Block` 的 MLP（c_fc 之后、c_proj 之前）。

`CausalSelfAttention` 是带因果掩码的多头自注意力：单个 `c_attn` 一次产出 q/k/v，拆成多个头并行算缩放点积，下三角 mask 截断未来信息，最后 `c_proj` 汇总各头。它对应 002「学什么」里的「多头自注意力」，其 mask 正好回答自检第 2 题。

`Block` 是标准 Transformer 块的 Pre-LN 实现：注意力子层 + MLP 子层，各配一个 LayerNorm 放在子层前、各自带残差连接。它把前面两个类串成完整结构——`ln_1(x) → CausalSelfAttention → 残差相加 → ln_2(x) → NewGELU 的 MLP → 残差相加`。002 自检第 3 题（Pre-LN vs Post-LN）在此定稿：minGPT/GPT-2 是 Pre-LN，主干不 norm、最终靠 `ln_f` 收尾；Post-LN 是主干每层 norm、需 warmup。

`GPT` 类把「配置解析 + 组网 + 初始化 + 优化器构建 + 前向 + 权重搬运 + 采样」收进一个类：配置走 XOR 校验 + model_type 查表两条互斥路径；组网顺序 embedding → n×Block → ln_f → lm_head 在此成形（`ln_f` 确实存在，Block 段关于 Pre-LN 需末尾兜底 norm 的推断得到证实）；初始化走「全量 N(0, 0.02²) + 残差投影二次缩放」两层。优化器侧的关键是 weight decay 只打在 Linear 矩阵权重上，bias/LayerNorm/Embedding 一律豁免；前向侧把 `idx(b,t) → wte+wpe 广播相加 → drop → n×Block → ln_f → lm_head → logits(b,t,V) → 摊平交叉熵` 的完整链路走通——这条带形状的链路就是 002 自检第 1 题的答案素材，`ignore_index=-1` 则是后续 SFT loss mask（阶段 3.6）的雏形。外围两件：`from_pretrained` 是权重搬运器，教学价值在「Conv1D→Linear 需转置」和 state_dict 逐 key 对齐技巧，本路线阶段 1 用不到（不加载 GPT-2 权重）；`generate` 是最小自回归采样循环，temperature 控制分布尖锐度、top-k 截断低概率候选，阶段 3.7 的「调 temperature / top-k 感受输出差异」就是在动这两个参数。

至此 310 行全部精读完毕：`NewGELU`（激活）→ `CausalSelfAttention`（注意力 + causal mask）→ `Block`（Pre-LN 残差块）→ `GPT`（组网/初始化/优化器/前向/采样），除训练循环的反传与更新（在 `trainer.py`，1.2 未精读）外，覆盖 002 阶段 1「学什么」清单的其余知识点，自检三题的素材均已落地（第 1 题在 forward 数据流、第 2 题在 mask 由来、第 3 题在 Pre-LN 判定）。

### 坑与备注

- `0.044715` 和 `√(2/π)` 是拟合常数，不是精确推导系数；这是 BERT / OpenAI GPT 的历史实现，照抄即可，不要试图「修正」。
- `torch.pow(x, 3.0)` 得到 x³：当 `|x| > 1` 时相对线性项放大绝对值；在括号内约 `|x| > 4.73` 后三次项占主导。外层 `tanh` 在大正输入下饱和到 `1`，输出 `≈x`；在大负输入下饱和到 `-1`，输出 `≈0`。半精度下 `x³` 若溢出为 `±inf`，按 `tanh(±inf)=±1` 代入，公式仍给出饱和结果。
- `register_buffer("bias", ...)` 存的是**常量 mask**，不进 `parameters()`，优化器不会更新它；但它会被 `state_dict` 保存、随 `.to(device)` 搬运——这点在手写复刻时容易漏（若漏掉，mask 需每次前向现算 `tril`）。
- `c_attn` 一次输出 `3C` 再 `split`，矩阵乘次数为一次而非三次；手写复刻时可对齐这个写法。
- `att.masked_fill(self.bias[:,:,:T,:T] == 0, -inf)` 的切片 `[:T,:T]` 是必要的：mask 预生成到 `block_size`，而实际序列 T 可能更短，不切片会形状不匹配。
- `y.transpose(1,2).contiguous().view(B,T,C)` 里的 `contiguous()` 不能省——`transpose` 后张量在内存里不连续，`view` 会报错；这是手写复刻常见坑。
- `mlpf` 用 lambda 闭包实现（第 88 行）是源码的个性化写法：手写复刻时写成普通方法 `def mlpf(self, x)` 完全等价，不必模仿 lambda；关键结构是「升维 4C → GELU → 降回 C → dropout」这条链不能变。
- `ln_1`/`ln_2` 的输出**只进子层分支，不进残差主干**（主干 `x` 从头到尾没被 norm 过）——这是 Pre-LN 的本质特征，也是 GPT 主体末尾必须补 `ln_f` 的原因；手写复刻时若把 norm 写到相加之后，就变成了 Post-LN，与源码 diff 会不一致。
- `lm_head` 是**独立矩阵**且无 bias：minGPT 没有做 GPT-2 原版的 weight tying（输入嵌入与输出投影共享权重），参数统计注释「不数 lm_head」只是报告口径，不是权重共享——手写复刻时容易误加 tie。
- 残差投影二次缩放 `0.02/sqrt(2*n_layer)` 只认名字后缀 `c_proj.weight`：`CausalSelfAttention.c_proj` 与 MLP 的 `mlp.c_proj` 都会被命中；层数越深缩得越小，补偿残差路径方差随层数累积。
- `_init_weights` 只描述单模块规则，`apply` 才是执行入口；漏掉 `apply` 全部参数保持 PyTorch 默认初始化，训练行为会不同。
- 豁免 weight decay 的理由：对 LayerNorm 的 weight 衰减会压制归一化尺度、对 Embedding 衰减会持续拉低稀有 token 的表示，bias 衰减无正则意义——decay 只该打在「参与特征变换的矩阵」上；手写复刻时漏掉分桶，loss 曲线虽能降但优化动力学与源码不同。
- `pos_emb (1, t, C)` 与 `tok_emb (b, t, C)` 相加靠广播：同一 batch 内所有样本共享同一套绝对位置嵌入（GPT-2 风格的可学习绝对位置编码，不是 RoPE/相对位置）。
- `ignore_index=-1` 是约定值不是 pad id：谁在 targets 里标 -1，谁的 logits 就不计 loss；1.1 脚本的 `SortDataset` 已在用（`y[: self.length - 1] = -1`，输入位置不计 loss、只在输出位置计）；阶段 3.6 的 SFT「只对 assistant 段算损失」就是把非 assistant 位置填 -1 实现的。
- forward 全程无 KV cache：每步训练都重算整段，`generate` 也只是朴素重算——minGPT 求教学清晰，不追求推理速度。
- `from_pretrained` 里 Conv1D 与 `nn.Linear` 的权重形状互为转置（OpenAI 存 `(in, out)`，Linear 是 `(out, in)`），漏 `.t()` 会被形状 assert 拦下；不转置直接 copy 是读 HF checkpoint 手写复刻时最容易踩的坑。
- `generate` 里 `top_k` 的实现取的是 `v[:, [-1]]`（第 k 大的值）当阈值，小于它的整行置 `-Inf`；`top_k=1` 时退化为贪心。temperature 趋 0 的极限同样是贪心，两者是不同的「收紧」手段。
- 第 181 行 `from transformers import ...` 写在函数内：属延迟导入（没装 transformers 时 `import mingpt.model` 不报错），是有明确技术理由的例外，与本项目「import 一律置顶」规则不冲突，只读不改。
- 滑动窗口截断（291 行 `idx[:, -block_size:]`）意味着超长上下文时**最早的前缀被丢弃**而非报错——模型对「窗口外」内容完全失忆，阶段 4 KV cache 公式（002 阶段 4 自检第 ② 题）会再遇到这条界线。

### 数据回填

1.2 不触发实测（004 该行「触发实测」为 `—`），003 无需回填。

## 1.3 手写最小 GPT block（2026-12-22 手写，未过关）

### 目标

不看原码手写最小 GPT block，即 `NewGELU` / `CausalSelfAttention` / `Block` 三个类，再与原码对照 diff。

### 操作记录

1. **建脚本**：新建 [script/phase1/1.3_gpt_block.py](../../script/phase1/1.3_gpt_block.py)，先搭骨架——三个类均继承 `nn.Module`，`NewGELU` 只有 `forward`，另两个类为 `__init__(self, config)` + `forward(self, x)`。骨架签名与 `model.py:21-93` 核对一致。
2. **整理导入**：`math` 作为标准库置顶，空行后放 `torch` / `torch.nn` / `torch.nn.functional` 三个第三方导入。
3. **填充实现**：写 `NewGELU` 的 tanh 近似；`CausalSelfAttention` 的 `c_attn` / `c_proj` / 两个 dropout / `register_buffer` 下三角 mask / qkv 拆分与多头视图 / 缩放点积 / `masked_fill` / `softmax` / 拼回与输出投影；`Block` 的两个 LayerNorm、`ModuleDict` 组织的 MLP 与 lambda `mlpf`，以及两行残差前向。
4. **未做对照 diff**：未逐行与原码比对，脚本也没有 `main` 与前向形状自检，未实际运行验证。

### 结论

三个类的结构均已写入脚本文件，但按 1.3 的过关线（不看源码手写 + 与原码对照 diff）未达标：并非完全盲写（写的时候参照了 1.2 精读笔记），且没有与原码逐行 diff。状态标未过关，按 004 新判定标准留痕但不阻断推进，缺口留待后续回补。

### 坑与备注

- 1.2 笔记列过的手写易漏点——`register_buffer` 常量 mask、`transpose` 后 `contiguous()`、`mlpf` 可写成普通方法、Pre-LN 顺序——本轮尚未在脚本中逐条验证，因为没做 diff 也没运行。
- `script/phase1/1.3_gpt_block.py` 目前只有类定义，无运行入口与断言，后续回补时先补一个喂假 batch 打印形状的自检。

### 数据回填

1.3 不触发实测（004 该行「触发实测」为 `—`），003 无需回填。

## 1.4 自检三题作答（2026-12-22 作答，未过关）

### 目标

对照 002 阶段 1 的三道自检题，检验 1.2 精读笔记与 1.3 手写复刻的理解程度；自检未过，按 004 的使用约定不得标记阶段完成。

### 操作记录

三题由本人先作答，再对照本文 1.2 精读记录核对，缺口由辅助提示补全。

**第 1 题：batch 从进入到 logits 输出的完整数据流（含张量形状）**

1. `idx (b,t)` → 查 `wte` → `tok_emb (b,t,C)`；
2. `pos = arange(0,t).unsqueeze(0)` → `(1,t)` → 查 `wpe` → `pos_emb (1,t,C)`；
3. `tok_emb` 与 `pos_emb` **广播相加** → `drop(embd_pdrop)` → `x (b,t,C)`；
4. 过 n 个 `Block`（每个输入输出都是 `(b,t,C)`，形状全程不变）→ `ln_f (b,t,C)`；
5. `lm_head` → `logits (b,t,V)`；
6. `targets` 非空时 `F.cross_entropy(logits.view(-1,V), targets.view(-1), ignore_index=-1)`：把 `(b,t,V)` 摊平成 `(b·t,V)` 逐 token 算平均交叉熵，返回 `(logits, loss)`。

**第 2 题：causal mask 三角形由来**

- 本人作答：「避免看到未来的数据」；「`-inf` 是通过掩码赋值的」。
- 对照核对：两点都答到点上。精确表述：`torch.tril` 生成下三角 mask，行号小于列号处为 0，语义是「第 i 个 token 只能看到 ≤ i 的位置」；`att.masked_fill(self.bias[:,:,:T,:T] == 0, -inf)` 把 mask 中为 0 的位置（未来 token）填负无穷，softmax 后这些位置概率变成 0，于是注意力矩阵呈下三角。mask 按 `[:T,:T]` 切片以适配实际序列长度 T。

**第 3 题：LayerNorm 放残差前 vs 残差后的区别（Pre-LN / Post-LN）**

- 本人作答：「minGPT 是 Pre-LN」；Pre-LN 与 Post-LN 的区别「不清楚」。
- 对照补充：
  - Pre-LN 写作 `x + sublayer(ln(x))`：norm 在残差分支内、子层之前，主干 `x` 从头到尾不被 norm。梯度可沿主干直通底层，训练稳、对学习率不敏感；代价是主干尺度不受约束，所以 GPT 在全部 Block 之后补了 `ln_f` 兜底归一化。
  - Post-LN 写作 `ln(x + sublayer(x))`：norm 作用在残差相加之后的主干上，每层主干都被 norm。表达更强，但梯度要穿过 norm 层，深了不稳，通常必须配 warmup。

### 结论

三题中第 2 题全部答对，第 3 题只答对「minGPT 是 Pre-LN」的判定，第 1 题的数据流形状链与第 3 题的 Pre-LN/Post-LN 区别未能独立写出。1.4 自检未过，标记未过关；按 004 使用约定，未过关留痕但不阻断推进，阶段 1 完成打卡已勾选，缺口留待后续回补。

### 数据回填

1.4 不触发实测（004 该行「触发实测」为 `—`），003 无需回填。
