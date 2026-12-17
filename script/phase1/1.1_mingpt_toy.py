#!/usr/bin/env python3
"""1.1 minGPT 玩具配置：在 CPU 上跑通排序任务并确认训练 loss 下降。

把官方 demo.ipynb 的排序玩具任务改写成可复现脚本。模型用 gpt-nano（3 层 /
3 头 / 48 维），device 显式锁 CPU，num_workers=0（阶段 0 实测 macOS 多 worker
极慢），set_seed 固定随机种子。运行：uv run python script/phase1/1.1_mingpt_toy.py
"""

import pickle
import sys
from pathlib import Path

import torch
from torch.utils.data import Dataset

# minGPT 源码放在项目根 references/ 下，不改 pyproject.toml，仅在导入前临时注入路径
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "references" / "minGPT"))

from mingpt.model import GPT  # noqa: E402
from mingpt.trainer import Trainer  # noqa: E402
from mingpt.utils import set_seed  # noqa: E402

SEED = 3407
TASK_LENGTH = 6
NUM_DIGITS = 3
MODEL_TYPE = "gpt-nano"
MAX_ITERS = 2000
BATCH_SIZE = 64
LEARNING_RATE = 5e-4
LOG_EVERY = 200


class SortDataset(Dataset):
    """排序玩具任务：输入是长度 6 的随机整数序列，目标是把它们升序排列。"""

    def __init__(self, split: str, length: int = TASK_LENGTH, num_digits: int = NUM_DIGITS):
        assert split in {"train", "test"}
        self.split = split
        self.length = length
        self.num_digits = num_digits

    def __len__(self) -> int:
        return 10000

    def get_vocab_size(self) -> int:
        return self.num_digits

    def get_block_size(self) -> int:
        return self.length * 2 - 1

    def __getitem__(self, idx: int):
        # 拒绝采样：按哈希固定划分 train/test，并偏向重复数字更多的样本
        while True:
            inp = torch.randint(self.num_digits, size=(self.length,), dtype=torch.long)
            if torch.rand(1).item() < 0.5 and inp.unique().nelement() > self.length // 2:
                continue
            h = hash(pickle.dumps(inp.tolist()))
            inp_split = "test" if h % 4 == 0 else "train"
            if inp_split == self.split:
                break

        sol = torch.sort(inp)[0]
        cat = torch.cat((inp, sol), dim=0)
        x = cat[:-1].clone()
        y = cat[1:].clone()
        y[: self.length - 1] = -1  # 只在输出位置计算 loss，输入位置忽略
        return x, y


def main() -> None:
    """按固定配置训练 gpt-nano，记录并判定首末 loss 是否下降。"""
    set_seed(SEED)
    train_dataset = SortDataset("train")

    model_config = GPT.get_default_config()
    model_config.model_type = MODEL_TYPE
    model_config.vocab_size = train_dataset.get_vocab_size()
    model_config.block_size = train_dataset.get_block_size()
    model = GPT(model_config)

    train_config = Trainer.get_default_config()
    train_config.device = "cpu"
    train_config.learning_rate = LEARNING_RATE
    train_config.max_iters = MAX_ITERS
    train_config.batch_size = BATCH_SIZE
    train_config.num_workers = 0
    trainer = Trainer(train_config, model, train_dataset)

    loss_history: list[tuple[int, float]] = []

    def record_loss(t: Trainer) -> None:
        if t.iter_num % LOG_EVERY == 0:
            value = t.loss.item()
            loss_history.append((t.iter_num, value))
            print(f"iter {t.iter_num:5d}: train loss {value:.5f}")

    trainer.set_callback("on_batch_end", record_loss)
    trainer.run()

    first_loss = loss_history[0][1]
    last_loss = loss_history[-1][1]
    print(f"首步 loss {first_loss:.5f} → 末步 loss {last_loss:.5f}，下降 {first_loss - last_loss:.5f}")
    print("结论：loss 下降，玩具配置跑通" if last_loss < first_loss else "结论：loss 未下降，需排查")


if __name__ == "__main__":
    main()
