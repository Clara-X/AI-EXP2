"""
可视化工具:把注意力权重矩阵画成热力图,
让学生直观看到"因果"= 下三角、以及每一行(query)如何分配注意力。

- plot_attention:玩具模块(随机权重)的注意力,02 章用。
- plot_token_attention:加载预训练权重后,真实文本上的注意力,06 章用。
"""

import torch
import numpy as np
import matplotlib.pyplot as plt


def plot_attention(module, x=None, n_embd=64, seed=1, tokens=None):
    """运行一次 module(x),把它保存的 self._att 画成热力图。"""
    if x is None:
        torch.manual_seed(seed)
        x = torch.randn(1, 8, n_embd)

    module.eval()
    with torch.no_grad():
        module(x)

    # 单头自己存 _att;多头由若干单头拼成,取第 0 个头的 _att
    att = getattr(module, "_att", None)
    if not torch.is_tensor(att):
        heads = getattr(module, "heads", None)
        if heads is not None and len(heads) > 0:
            att = getattr(heads[0], "_att", None)
    if not torch.is_tensor(att):
        print("模块没有保存 _att,无法可视化。确认 forward 里有 `self._att = att.detach()`。")
        return

    # 单头注意力 _att 形状 (B,T,T);若是 (B,nh,T,T) 则取第 0 个样本、第 0 个头
    if att.dim() == 4:
        att = att[0, 0].cpu().numpy()
    else:
        att = att[0].cpu().numpy()
    T = att.shape[0]
    labels = tokens if tokens is not None else [f"t{i}" for i in range(T)]

    fig, ax = plt.subplots(figsize=(5, 4.2))
    im = ax.imshow(att, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(T))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(T))
    ax.set_yticklabels(labels)
    # 用英文标签,避免学生机器缺中文字体时显示成方框
    ax.set_xlabel("Key  (attended position)")
    ax.set_ylabel("Query  (current position)")
    ax.set_title("Attention weights  (should be lower-triangular)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.show()


_DEPTH_ALIAS = {"浅层": "shallow", "中间层": "middle", "中间": "middle", "深层": "deep"}


def plot_token_attention(model, idx, tokens, depth="middle"):
    """加载预训练权重后,看模型在真实文本上的注意力(对该层**所有头取平均**)。

    跑一次 model(idx) —— 这正是"生成第一个新 token"时模型做的那次前向。前向后,每个注意力头都把
    自己的注意力矩阵存在了 `_att` 里;这里把指定深度那一层的**所有头平均**起来,用真实 token 文本画热力图。
    （单看某一个头往往很噪;对一整层取平均,更能看出"这一层整体在关注哪里"。）

    每一行(query)= 该位置在预测下一个词时,把注意力分给了哪些更早的 token;
    **最下面那一行(红框)就是序列最后一个位置 —— 模型用它来生成第一个新 token。**

    参数:
      model:加载好预训练权重的 GPT;idx:prompt 的 token id,形状 (1, T);
      tokens:与 idx 对应的 T 个 token 文本(逐个 decode 得到);
      depth:看哪一层 —— 'shallow'(浅层)/ 'middle'(中间层)/ 'deep'(深层)。
    """
    depth = _DEPTH_ALIAS.get(depth, str(depth).lower())
    n_layer = len(model.transformer.h)
    layer_of = {"shallow": 0, "middle": n_layer // 2, "deep": n_layer - 1}
    if depth not in layer_of:
        print("depth 取 'shallow' / 'middle' / 'deep' 之一(浅层 / 中间层 / 深层)。")
        return
    layer = layer_of[depth]

    model.eval()
    with torch.no_grad():
        model(idx)
    heads = getattr(model.transformer.h[layer].attn, "heads", None)
    if heads is None or len(heads) == 0 or not torch.is_tensor(getattr(heads[0], "_att", None)):
        print("取不到注意力。确认模型已加载,且 SingleHeadAttention.forward 里有 `self._att = att.detach()`。")
        return

    # 把这一层所有头的注意力叠起来取平均 -> (T, T)
    A = torch.stack([h._att[0] for h in heads], dim=0).mean(0).cpu().numpy().copy()
    T = A.shape[0]
    A[np.triu_indices(T, k=1)] = np.nan    # 上三角(未来)留白,只看因果范围内的注意力
    labels = [(t.strip() or t.replace(" ", "_")) for t in tokens][:T]

    fig, ax = plt.subplots(figsize=(0.6 * T + 2, 0.6 * T + 1.5))
    im = ax.imshow(A, cmap="viridis")      # 自动配色:真实注意力数值偏小,自适应更清楚
    ax.set_xticks(range(T)); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(T)); ax.set_yticklabels(labels)
    ax.set_xlabel("Key  (attended input token)")
    ax.set_ylabel("Query  (current token)")
    ax.set_title(f"Attention on the prompt — {depth} layer (#{layer}), mean of {len(heads)} heads")
    # 高亮最后一行:生成第一个新 token 时实际用到的那一行注意力
    ax.add_patch(plt.Rectangle((-0.5, T - 1.5), T, 1, fill=False, edgecolor="red", lw=2.5))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.show()
