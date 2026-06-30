"""
结构占位实现(structure-only skeletons)。

这里的类**只定义层结构**(与各章 notebook 里给好的 `__init__` 完全一致),
`forward` 一律不实现 —— 故意不在工具包里留下任何可抄的实现代码。

用途仅有一个:Chapter 00 用 `GPT(GPTConfig(...))` 打印模型骨架、统计参数量时,
需要一个能被构造和 `print` 的默认 Block。真正的计算逻辑由学生在 02–05 章亲手实现,
最终模型(Chapter 06)也是用学生保存的模块搭成,不会用到这里的占位 forward。
"""

import torch
import torch.nn as nn

_STUB = "结构占位实现:forward 未提供。请在对应章节亲手实现,或使用你保存到 student_modules.py 的模块。"


class SingleHeadAttention(nn.Module):
    def __init__(self, n_embd, head_size, block_size, bias=False):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=bias)
        self.query = nn.Linear(n_embd, head_size, bias=bias)
        self.value = nn.Linear(n_embd, head_size, bias=bias)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.head_size = head_size

    def forward(self, x):
        raise NotImplementedError(_STUB)


class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, bias=True, dropout=0.0):
        super().__init__()
        assert n_embd % n_head == 0
        head_size = n_embd // n_head
        self.heads = nn.ModuleList([
            SingleHeadAttention(n_embd, head_size, block_size, bias=bias)
            for _ in range(n_head)
        ])
        self.c_proj = nn.Linear(n_embd, n_embd, bias=bias)
        self.n_head = n_head
        self.n_embd = n_embd

    def forward(self, x):
        raise NotImplementedError(_STUB)


class MLP(nn.Module):
    def __init__(self, n_embd, bias=True, dropout=0.0):
        super().__init__()
        self.c_fc = nn.Linear(n_embd, 4 * n_embd, bias=bias)
        self.c_proj = nn.Linear(4 * n_embd, n_embd, bias=bias)

    def forward(self, x):
        raise NotImplementedError(_STUB)


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, bias=True, dropout=0.0):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadAttention(n_embd, n_head, block_size, bias=bias)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd, bias=bias)

    def forward(self, x):
        raise NotImplementedError(_STUB)
