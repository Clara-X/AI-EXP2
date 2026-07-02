"""本文件由各章 notebook 的"保存"单元自动生成,汇集学生实现的模块,
供 Chapter 05 / 06 导入。请不要手动编辑——在对应章节改好代码后重新运行保存单元即可。
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# <<<BEGIN SingleHeadAttention>>>
class SingleHeadAttention(nn.Module):
    def __init__(self, n_embd, head_size, block_size, bias=False):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=bias) # 权重矩阵 W_K
        self.query = nn.Linear(n_embd, head_size, bias=bias) # 权重矩阵 W_Q
        self.value = nn.Linear(n_embd, head_size, bias=bias) # 权重矩阵 W_V
        # 下三角矩阵:tril[i, j] = 1 当 j <= i,否则 0。
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.head_size = head_size

    def forward(self, x):
        B, T, C = x.shape # (batch_size, seq_length, embedding_dim)

        # ---- TODO 1: 把输入 x 分别投影成 query / key / value向量(各 (B, T, head_size)) ----
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # ---- TODO 2: 计算缩放点积注意力分数 att,形状 (B, T, T) ----
        att = q @ k.transpose(-2, -1) / math.sqrt(self.head_size)

        # ---- TODO 3: 因果掩码——屏蔽未来位置 ----
        att = att.masked_fill(self.tril[:T, :T] == 0, float('-inf'))

        # ---- TODO 4: 沿最后一维归一化成注意力权重(每行和为 1) ----
        att = F.softmax(att, dim=-1)

        self._att = att.detach() if torch.is_tensor(att) else None  # (已提供) 保存供可视化

        # ---- TODO 5: 用注意力权重对 v 加权求和,得到输出 (B, T, head_size) ----
        out = att @ v

        return out
# <<<END SingleHeadAttention>>>

# <<<BEGIN MultiHeadAttention>>>
class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        assert n_embd % n_head == 0
        head_size = n_embd // n_head
        # 并排放 n_head 个你在 02 章实现的单头注意力
        self.heads = nn.ModuleList([
            SingleHeadAttention(n_embd, head_size, block_size, bias=True)
            for _ in range(n_head)
        ])
        self.c_proj = nn.Linear(n_embd, n_embd)   # 输出投影

    def forward(self, x):
        # ---- TODO 1: 让每个头各自处理 x,把所有头的输出在最后一维(特征维)拼接成 (B, T, C) ----
        out = torch.cat([head(x) for head in self.heads], dim=-1)

        # ---- TODO 2: 把拼接结果过输出投影 c_proj ----
        out = self.c_proj(out)

        return out
# <<<END MultiHeadAttention>>>

# <<<BEGIN MLP>>>
class MLP(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.c_fc   = nn.Linear(n_embd, 4 * n_embd)   # 升维 4 倍
        self.c_proj = nn.Linear(4 * n_embd, n_embd)   # 压回原维度

    def forward(self, x):
        # ---- TODO 1: 过第一层 c_fc,把维度放大到 4*n_embd ----
        x = self.c_fc(x)

        # GELU 激活  ----
        x = F.gelu(x, approximate='tanh')

        # ---- TODO 2: 过第二层 c_proj,压回 n_embd ----
        x = self.c_proj(x)

        return x
# <<<END MLP>>>

# <<<BEGIN Block>>>
class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadAttention(n_embd, n_head, block_size)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp  = MLP(n_embd)

    def forward(self, x):
        # ---- TODO 1: 第一个子层 —— LayerNorm(ln_1) -> 注意力(attn) -> 残差加回 x ----
        x = x + self.attn(self.ln_1(x))

        # ---- TODO 2: 第二个子层 —— LayerNorm(ln_2) -> 前馈(mlp) -> 残差加回 x ----
        x = x + self.mlp(self.ln_2(x))

        return x
# <<<END Block>>>
