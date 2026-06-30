"""
课程实验的辅助工具（数据加载、评估、报告）。

>>> 学生不需要修改、也不需要细读这个文件 <<<
所有「需要你实现」的内容都在 notebook 里以 TODO 的形式标出。
"""
# === HuggingFace 镜像 / 缓存 ===========================================
import os as _os
_os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
_os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
# =====================================================================

import re
import math
import json
from functools import partial

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from datasets import load_dataset

# --------------------------------------------------------------------------- #
# TinyStories 数据集相关（arXiv:2305.07759，儿童故事续写）
# --------------------------------------------------------------------------- #

# 每条故事按 token 数前 20% 切成 prompt（故事开头），剩下 80% 当作 response（续写）

class _TinyStoriesDataset(Dataset):
    """TinyStories 数据集。
    每条样本拆分为 prompt（故事开头）+ response（故事剩余部分）。
    prompt_ratio 控制开头占比，默认取前 20% 作为 prompt。
    """
    def __init__(self, raw, tok, max_len, prompt_ratio=0.2):
        self.raw = raw
        self.tok = tok
        self.max_len = max_len
        self.prompt_ratio = prompt_ratio

    def __len__(self):
        return len(self.raw)

    def __getitem__(self, i):
        ex = self.raw[i]
        text = ex["text"].strip() + self.tok.eos_token

        all_ids = self.tok(text, truncation=True, max_length=self.max_len,
                           add_special_tokens=False)["input_ids"]

        # 拆分 prompt / response
        split_pos = max(1, int(len(all_ids) * self.prompt_ratio))
        p_ids = all_ids[:split_pos]
        r_ids = all_ids[split_pos:]

        return {"prompt_ids": p_ids, "response_ids": r_ids,
                "question": self.tok.decode(p_ids, skip_special_tokens=True),
                "gold": self.tok.decode(r_ids, skip_special_tokens=True),
                "gold_number": ""}


def _collate_train(batch, tok):
    """右 padding；返回 input_ids / attention_mask / response_mask。"""
    pad = tok.pad_token_id
    full = [b["prompt_ids"] + b["response_ids"] for b in batch]
    L = max(len(x) for x in full)
    input_ids = torch.full((len(batch), L), pad, dtype=torch.long)
    attn      = torch.zeros((len(batch), L), dtype=torch.long)
    rmask     = torch.zeros((len(batch), L), dtype=torch.long)
    for i, b in enumerate(batch):
        n  = len(b["prompt_ids"]) + len(b["response_ids"])
        pl = len(b["prompt_ids"])
        input_ids[i, :n]   = torch.tensor(b["prompt_ids"] + b["response_ids"])
        attn     [i, :n]   = 1
        rmask    [i, pl:n] = 1
    return {"input_ids": input_ids, "attention_mask": attn,
            "response_mask": rmask}


def _collate_prompt(batch, tok):
    """左 padding；用于 rollout/generate。"""
    pad = tok.pad_token_id
    L = max(len(b["prompt_ids"]) for b in batch)
    input_ids = torch.full((len(batch), L), pad, dtype=torch.long)
    attn      = torch.zeros((len(batch), L), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["prompt_ids"])
        input_ids[i, L-n:] = torch.tensor(b["prompt_ids"])
        attn     [i, L-n:] = 1
    return {"input_ids": input_ids, "attention_mask": attn,
            "question": [b["question"] for b in batch],
            "gold": [b["gold"] for b in batch],
            "gold_number": [b["gold_number"] for b in batch]}


def make_dataloaders(tokenizer, n_train, n_test, batch_size,
                     max_len, prompt_ratio=0.2, seed=0):
    """加载 TinyStories 并返回训练/测试用的 DataLoader。
    使用 HuggingFace 上的 roneneldan/TinyStories 数据集（arXiv:2305.07759）。
    """
    ds = load_dataset("roneneldan/TinyStories")
    train_full = ds["train"].shuffle(seed=seed)
    valid_full = ds["validation"].shuffle(seed=seed)

    # 取子集
    train_raw = train_full.select(range(min(n_train, len(train_full))))
    test_raw  = valid_full.select(range(min(n_test, len(valid_full))))

    train_ds = _TinyStoriesDataset(train_raw, tokenizer, max_len, prompt_ratio)
    test_ds  = _TinyStoriesDataset(test_raw,  tokenizer, max_len, prompt_ratio)

    return {
        "train_raw": train_raw,
        "test_raw":  test_raw,
        "train_loader_ce": DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            collate_fn=partial(_collate_train,  tok=tokenizer)),
        "train_loader_rl": DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            collate_fn=partial(_collate_prompt, tok=tokenizer)),
        "test_loader_ce":  DataLoader(
            test_ds,  batch_size=batch_size, shuffle=False,
            collate_fn=partial(_collate_train,  tok=tokenizer)),
        "test_loader_rl":  DataLoader(
            test_ds,  batch_size=batch_size, shuffle=False,
            collate_fn=partial(_collate_prompt, tok=tokenizer)),
    }


# --------------------------------------------------------------------------- #
# 评估
# --------------------------------------------------------------------------- #
@torch.no_grad()
def response_perplexity(model, loader, device):
    """在 loader 上、只在 response 位置上计算的 perplexity。"""
    model.eval()
    nll_sum, n_tok = 0.0, 0
    for b in loader:
        ids  = b["input_ids"].to(device)
        attn = b["attention_mask"].to(device)
        rm   = b["response_mask"].to(device)
        logits = model(input_ids=ids, attention_mask=attn).logits[:, :-1].float()
        labels = ids[:, 1:]
        mask   = rm[:, 1:].float()
        logp   = F.log_softmax(logits, dim=-1)
        nll    = -logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        nll_sum += (nll * mask).sum().item()
        n_tok   += mask.sum().item()
    return math.exp(nll_sum / max(n_tok, 1))


def compute_rouge_l(preds, refs):
    """计算预测与参考答案之间的平均 ROUGE-L F1 分数。"""
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = []
    for pred, ref in zip(preds, refs):
        if not pred.strip():
            scores.append(0.0)
            continue
        s = scorer.score(ref, pred)
        scores.append(s["rougeL"].fmeasure)
    return sum(scores) / max(len(scores), 1)


@torch.no_grad()
def sample_responses(model, loader, tok, device,
                     max_new_tokens=256, do_sample=False):
    """对 loader 中每条 prompt 生成续写；返回 preds / refs / questions / gold_numbers。"""
    model.eval()
    tok.padding_side = "left"
    preds, refs, questions, gold_numbers = [], [], [], []
    for b in loader:
        ids  = b["input_ids"].to(device)
        attn = b["attention_mask"].to(device)
        out  = model.generate(input_ids=ids, attention_mask=attn,
                              max_new_tokens=max_new_tokens,
                              do_sample=do_sample,
                              pad_token_id=tok.eos_token_id)
        gen = out[:, ids.shape[1]:]
        for j in range(gen.shape[0]):
            txt = tok.decode(gen[j], skip_special_tokens=True).strip()
            preds.append(txt)
            refs.append(b["gold"][j])
            questions.append(b["question"][j])
            gold_numbers.append(b["gold_number"][j])
    return preds, refs, questions, gold_numbers


def make_reporter(tokenizer, test_loader_ce, test_loader_rl, device,
                  history=None, n_show=2, max_new_tokens=256):
    """创建一个 report 闭包：report(name, model) 会在 DollyEval 上跑 PPL 和 ROUGE-L。"""
    history = history if history is not None else {}

    def report(name, model):
        ppl = response_perplexity(model, test_loader_ce, device)
        preds, refs, _, _ = sample_responses(
            model, test_loader_rl, tokenizer, device,
            max_new_tokens=max_new_tokens, do_sample=False)
        rouge_l = compute_rouge_l(preds, refs)
        history[name] = {"ppl": ppl, "rouge_l": rouge_l}
        print(f"[{name}]  Validation PPL = {ppl:.3f}  |  ROUGE-L = {rouge_l:.4f}")
        return history[name]

    report.history = history
    return report


def setup_lab(
    teacher_name="gpt2-xl",
    student_name="gpt2-medium",
    n_train=1000, n_test=100,
    max_len=512, prompt_ratio=0.2,
    num_steps=500, batch_size=4, lr=5e-5, grad_clip=1.0,
    kd_temperature=1.0, rollout_temperature=1.0,
    save_every=100,
    seed=42, ckpt_dir="checkpoints",
    load_teacher=True, verbose=True,
):
    """
    一次性配置课程实验的所有依赖（设种子、加载模型 / 数据 / 评估器 / 辅助函数）。
    在 notebook 中典型调用方式：
        import lab_utils
        globals().update(lab_utils.setup_lab())
    之后 tokenizer / teacher / train_loader_ce / report / make_fresh_student / ...
    都会作为顶层名字可用。

    实验设置：
    - 教师: gpt2-xl (1.5B)
    - 学生: gpt2-medium (340M)
    - 训练/评测数据: TinyStories (arXiv:2305.07759)
    - 评估指标: Validation PPL + ROUGE-L
    """
    import os, copy, random
    import numpy as np
    import torch
    from transformers import GPT2LMHeadModel, GPT2Tokenizer

    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(ckpt_dir, exist_ok=True)

    # ---------- tokenizer ----------
    tokenizer = GPT2Tokenizer.from_pretrained(student_name)
    tokenizer.pad_token = tokenizer.eos_token

    # ---------- teacher (frozen) ----------
    if load_teacher:
        _dtype = torch.float16 if DEVICE == "cuda" else torch.float32
        teacher = GPT2LMHeadModel.from_pretrained(
            teacher_name, torch_dtype=_dtype).to(DEVICE)
        teacher.eval()
        teacher.requires_grad_(False)
    else:
        teacher = None

    # ---------- student init snapshot ----------
    _pretrained = GPT2LMHeadModel.from_pretrained(student_name)
    student_init_state = copy.deepcopy(_pretrained.state_dict())
    del _pretrained
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    # ---------- data ----------
    loaders = make_dataloaders(
        tokenizer, n_train=n_train, n_test=n_test, batch_size=batch_size,
        max_len=max_len, prompt_ratio=prompt_ratio, seed=seed,
    )

    # ---------- reporter ----------
    report = make_reporter(
        tokenizer, loaders["test_loader_ce"], loaders["test_loader_rl"],
        DEVICE, max_new_tokens=int(max_len * (1 - prompt_ratio)),
    )

    # ---------- student helpers ----------
    def make_fresh_student():
        s = GPT2LMHeadModel.from_pretrained(student_name).to(DEVICE)
        s.load_state_dict(student_init_state)
        s.train()
        return s

    def make_optimizer(model, _lr=lr):
        return torch.optim.AdamW(model.parameters(), lr=_lr)

    def save_student(model, name, step=None):
        if step is not None:
            path = os.path.join(ckpt_dir, f"{name}_step{step}.pt")
        else:
            path = os.path.join(ckpt_dir, f"{name}.pt")
        torch.save(model.state_dict(), path)
        print(f"saved -> {path}")
        return path

    if verbose:
        if teacher is not None:
            print(f"teacher: {teacher_name}  params: {sum(p.numel() for p in teacher.parameters())/1e6:.1f}M")
        print(f"student: {student_name}  params: {sum(v.numel() for v in student_init_state.values())/1e6:.1f}M")
        print(f"device: {DEVICE}")
        print(f"train samples: {len(loaders['train_raw'])}, test samples: {len(loaders['test_raw'])}")

    return {
        "tokenizer": tokenizer,
        "teacher": teacher,
        "student_init_state": student_init_state,
        "train_raw":       loaders["train_raw"],
        "test_raw":        loaders["test_raw"],
        "train_loader_ce": loaders["train_loader_ce"],
        "train_loader_rl": loaders["train_loader_rl"],
        "test_loader_ce":  loaders["test_loader_ce"],
        "test_loader_rl":  loaders["test_loader_rl"],
        "report": report,
        "make_fresh_student": make_fresh_student,
        "make_optimizer": make_optimizer,
        "save_student": save_student,
        "LOSSES": {},
        # constants
        "DEVICE": DEVICE,
        "STUDENT_NAME": student_name,
        "TEACHER_NAME": teacher_name,
        "NUM_STEPS": num_steps,
        "BATCH_SIZE": batch_size,
        "LR": lr,
        "GRAD_CLIP": grad_clip,
        "KD_TEMPERATURE": kd_temperature,
        "ROLLOUT_TEMPERATURE": rollout_temperature,
        "MAX_PROMPT_LEN": int(max_len * prompt_ratio),
        "MAX_RESP_LEN": int(max_len * (1 - prompt_ratio)),
        "SAVE_EVERY": save_every,
        "CKPT_DIR": ckpt_dir,
    }
