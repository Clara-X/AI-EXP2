"""
完整 GPT 模型 + 加载 OpenAI 预训练权重(Chapter 06)。

结构与命名严格对齐 HuggingFace GPT2 / nanoGPT,因此 from_pretrained 能把
官方权重逐一拷进来。学生在 02–05 章实现的模块(MultiHeadAttention / MLP / Block)
就是这里 Block 内部用到的同一批积木。

权重默认从仓库**上一级目录**的 `../models/gpt2/` 加载(避免把 ~500MB 权重塞进仓库),
学生离线即可推理;若本地目录不存在,会自动回退到联网下载("gpt2" 等模型名)。
"""

import os
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._preview import Block as _DefaultBlock   # 仅作结构占位(forward 未实现),供 ch00 打印骨架


# 仓库根目录的**上一级**(lab_utils 的祖父级),里面预置了 ../models/gpt2/ 等本地权重
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
LOCAL_MODELS_DIR = os.path.abspath(os.path.join(_REPO_ROOT, os.pardir, "models"))


def resolve_model_path(model_type: str) -> str:
    """把 'gpt2' 之类的模型名解析为本地路径(若已下载到 ../models/<model_type>/),
    否则原样返回 —— transformers 会按名字去 HuggingFace 网络下载作为兜底。
    """
    local = os.path.join(LOCAL_MODELS_DIR, model_type)
    if os.path.isdir(local) and os.path.isfile(os.path.join(local, "config.json")):
        return local
    return model_type


@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50257
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True


class GPT(nn.Module):
    def __init__(self, config, block_cls=None):
        """block_cls: 用来堆叠的 Transformer Block 类。
        不传时只用一个**结构占位 Block**(forward 未实现,仅供 ch00 打印骨架/统计参数量);
        Chapter 06 会传入**学生自己实现的 Block**,从而让最终模型完全由学生代码搭成。
        注意 block 用 3 个参数构造,以兼容学生 Block 的签名 (n_embd, n_head, block_size)。
        """
        super().__init__()
        self.config = config
        Block = block_cls if block_cls is not None else _DefaultBlock
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),   # token embedding
            wpe=nn.Embedding(config.block_size, config.n_embd),   # 可学习的位置编码
            drop=nn.Dropout(config.dropout),
            h=nn.ModuleList([
                Block(config.n_embd, config.n_head, config.block_size)
                for _ in range(config.n_layer)
            ]),
            ln_f=nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # 权重共享:输入 embedding 与输出投影共用同一张矩阵(GPT-2 的做法)
        self.transformer.wte.weight = self.lm_head.weight

    def forward(self, idx):
        B, T = idx.shape
        device = idx.device
        pos = torch.arange(0, T, dtype=torch.long, device=device)

        tok_emb = self.transformer.wte(idx)     # (B, T, n_embd)
        pos_emb = self.transformer.wpe(pos)     # (T, n_embd)
        x = self.transformer.drop(tok_emb + pos_emb)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)                # (B, T, vocab_size)
        return logits

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """自回归生成:每步取最后一个位置的 logits,采样下一个 token 接到末尾。"""
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            logits = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

    @classmethod
    def from_pretrained(cls, model_type="gpt2", block_cls=None):
        """下载 HuggingFace 上的 OpenAI GPT-2 权重,搬进我们自己的模型。

        block_cls: 见 __init__——Chapter 06 传入学生自己的 Block,让最终模型由学生代码搭成。

        两处需要"翻译":
        1) HF 的注意力/MLP 线性层用 Conv1D 存权重,形状是 nn.Linear 的转置,拷贝时要 .t();
        2) HF 把所有头的 Q/K/V 融合成一个 c_attn(输出 3*n_embd)。我们的多头注意力写成
           n_head 个独立的单头(每个头有自己的 key/query/value),所以先把融合权重 (3C, C)
           按行切成 q/k/v 三大段,再把每一段按头切成 head_size 一份,分别填给对应的头 ——
           这与融合写法严格等价。
        """
        from transformers import GPT2LMHeadModel

        config_args = {
            "gpt2":        dict(n_layer=12, n_head=12, n_embd=768),    # 124M
            "gpt2-medium": dict(n_layer=24, n_head=16, n_embd=1024),   # 350M
            "gpt2-large":  dict(n_layer=36, n_head=20, n_embd=1280),   # 774M
            "gpt2-xl":     dict(n_layer=48, n_head=25, n_embd=1600),   # 1558M
        }[model_type]
        config = GPTConfig(vocab_size=50257, block_size=1024, bias=True, **config_args)
        model = cls(config, block_cls=block_cls)
        sd = model.state_dict()

        # 优先走仓库**上一级**的 ../models/<model_type>/(已预下载),没有就回退到名字让 transformers 联网拉取
        weights_src = resolve_model_path(model_type)
        hf = GPT2LMHeadModel.from_pretrained(weights_src)
        hf = hf.state_dict()
        C = config.n_embd
        hs = C // config.n_head            # 每个头的维度

        def put(dst, tensor):
            assert sd[dst].shape == tensor.shape, f"{dst}: {sd[dst].shape} vs {tuple(tensor.shape)}"
            with torch.no_grad():
                sd[dst].copy_(tensor)

        # 顶层:token/位置 embedding 与最后的 LayerNorm(名字与 HF 一致,直接拷)
        put("transformer.wte.weight", hf["transformer.wte.weight"])
        put("transformer.wpe.weight", hf["transformer.wpe.weight"])
        put("transformer.ln_f.weight", hf["transformer.ln_f.weight"])
        put("transformer.ln_f.bias", hf["transformer.ln_f.bias"])
        # lm_head 与 wte 权重共享,已随 wte 一起就位

        for i in range(config.n_layer):
            d, s = f"transformer.h.{i}.", f"transformer.h.{i}."
            for ln in ("ln_1", "ln_2"):
                put(d + ln + ".weight", hf[s + ln + ".weight"])
                put(d + ln + ".bias", hf[s + ln + ".bias"])
            # 注意力:融合 c_attn (Conv1D, (C,3C)) -> 转置成 (3C,C) -> 先按行切成 q/k/v 三大段
            w = hf[s + "attn.c_attn.weight"].t()   # (3C, C)
            b = hf[s + "attn.c_attn.bias"]         # (3C,)
            qw, kw, vw = w[0:C], w[C:2 * C], w[2 * C:3 * C]      # 各 (C, C)
            qb, kb, vb = b[0:C], b[C:2 * C], b[2 * C:3 * C]      # 各 (C,)
            # 再把每一大段按头切成 head_size 一份,填给第 j 个单头的 query/key/value
            for j in range(config.n_head):
                r = slice(j * hs, (j + 1) * hs)
                hd = d + f"attn.heads.{j}."
                put(hd + "query.weight", qw[r]); put(hd + "query.bias", qb[r])
                put(hd + "key.weight",   kw[r]); put(hd + "key.bias",   kb[r])
                put(hd + "value.weight", vw[r]); put(hd + "value.bias", vb[r])
            put(d + "attn.c_proj.weight", hf[s + "attn.c_proj.weight"].t())
            put(d + "attn.c_proj.bias", hf[s + "attn.c_proj.bias"])
            # MLP:c_fc / c_proj 同为 Conv1D,需转置
            put(d + "mlp.c_fc.weight", hf[s + "mlp.c_fc.weight"].t())
            put(d + "mlp.c_fc.bias", hf[s + "mlp.c_fc.bias"])
            put(d + "mlp.c_proj.weight", hf[s + "mlp.c_proj.weight"].t())
            put(d + "mlp.c_proj.bias", hf[s + "mlp.c_proj.bias"])
        return model
