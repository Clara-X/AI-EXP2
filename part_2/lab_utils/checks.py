"""
单元检查 (unit checks),供 Chapter 02–05 使用。

判题不再依赖任何"参考实现源码"(已从工具包移除,避免泄漏答案)。改为离线预生成的
**标准数据** `check_data.pt`:每个模块存了一组固定权重 + 3 组 (输入, 标准输出)。

每个检查函数:
  1) 构造学生模块,把固定权重 `load_state_dict` 进去 —— 比较的是 *计算逻辑*,与初始化无关;
  2) 对 3 组固定输入跑 forward,与预存的标准输出逐一数值对拍;
  3) 另外验证形状 / softmax 归一 / 因果性,每项打印 ✅ 或带提示的 ❌。
"""

import os

import torch

_GREEN, _RED, _END = "\033[92m", "\033[91m", "\033[0m"

# 数值对拍容差。容忍不同机器 / torch 版本的浮点差异(正确实现通常差 <1e-5);
# 结构性错误(漏缩放、漏掩码、接线写反等)偏差远大于此,稳定判错。
# 1e-4 仍能判出精确 GELU(与 tanh 近似差 ~1.5e-4 > 1e-4)。
_ATOL = 1e-4

_DATA = None
_DATA_PATH = os.path.join(os.path.dirname(__file__), "check_data.pt")


def _data(key):
    global _DATA
    if _DATA is None:
        try:
            _DATA = torch.load(_DATA_PATH, weights_only=True)
        except Exception:  # noqa: BLE001  老版本 torch 无 weights_only 参数
            _DATA = torch.load(_DATA_PATH)
    return _DATA[key]


def _ok(msg):
    print(f"{_GREEN}✅ {msg}{_END}")


def _fail(msg):
    print(f"{_RED}❌ {msg}{_END}")


def _build_and_load(StudentClass, config, sd):
    """构造学生模块并装入固定权重。返回 (module, 错误信息)。"""
    try:
        student = StudentClass(**config)
    except Exception as e:  # noqa: BLE001
        return None, f"构造模块失败(请勿改动 __init__ 的参数):{type(e).__name__}: {e}"
    try:
        student.load_state_dict(sd)
    except Exception as e:  # noqa: BLE001
        return None, f"模块结构与预期不一致,无法装入标准权重:{e}"
    student.eval()
    return student, None


def _forward(student, x):
    """跑一次 forward,返回 (out, 错误信息)。"""
    try:
        with torch.no_grad():
            out = student(x)
    except NotImplementedError:
        return None, "forward 里还有没填的 TODO。"
    except Exception as e:  # noqa: BLE001
        return None, f"forward 运行报错:{type(e).__name__}: {e}"
    if not torch.is_tensor(out):
        return None, "forward 返回的不是张量(很可能 TODO 还留着 None)。把每个 None 替换成你的实现。"
    return out, None


def _get_att(module):
    """取出注意力权重:单头直接看 _att;多头由若干单头拼成,看第 0 个头的 _att。"""
    att = getattr(module, "_att", None)
    if torch.is_tensor(att):
        return att
    heads = getattr(module, "heads", None)
    if heads is not None and len(heads) > 0:
        return getattr(heads[0], "_att", None)
    return None


def _softmax_check(student):
    att = _get_att(student)
    if not torch.is_tensor(att):
        return None
    row_sum = att.sum(dim=-1)
    return torch.allclose(row_sum, torch.ones_like(row_sum), atol=1e-5)


def _causality_check(student, x, out, prefix_len):
    """改动序列后半段的输入,前半段输出应不变(因果性)。"""
    B, T = x.shape[0], x.shape[1]
    x2 = x.clone()
    x2[:, prefix_len:, :] = torch.randn(B, T - prefix_len, x.shape[2])
    with torch.no_grad():
        out2 = student(x2)
    return torch.allclose(out[:, :prefix_len], out2[:, :prefix_len], atol=1e-5)


def _numeric_check(student, inputs, outputs, diag):
    """对 3 组固定输入逐一与标准输出对拍。返回 (是否全过, 第一组的 (x, out))。"""
    passed = True
    first = None
    gt_shape = tuple(outputs[0].shape)
    for i, (x, y_gt) in enumerate(zip(inputs, outputs), 1):
        out, err = _forward(student, x)
        if err:
            _fail(f"第 {i} 组输入:{err}")
            return False, None
        if first is None:
            first = (x, out)
        if tuple(out.shape) != tuple(y_gt.shape):
            _fail(f"第 {i} 组输出形状错误:期望 {tuple(y_gt.shape)},得到 {tuple(out.shape)}"); passed = False
            continue
        if torch.allclose(out, y_gt, atol=_ATOL):
            _ok(f"第 {i} 组输入 {tuple(x.shape)} → 输出与标准答案一致")
        else:
            diff = (out - y_gt).abs().max().item()
            _fail(f"第 {i} 组输入 {tuple(x.shape)}:数值不一致(最大偏差 {diff:.2e})。{diag}"); passed = False
    return passed, first


def _finish(passed):
    print()
    if passed:
        print(f"{_GREEN}\U0001f389 全部通过!{_END}")
    else:
        print(f"{_RED}还有项目未通过,按上面的提示修改后重新运行本单元。{_END}")
    return passed


# ===========================================================================
# Chapter 02
# ===========================================================================
def check_single_head(StudentClass, **_ignored):
    d = _data("single_head")
    student, err = _build_and_load(StudentClass, d["config"], d["state_dict"])
    if err:
        _fail(err + "（层应命名 key/query/value）")
        return False

    diag = "查:① 缩放 1/√head_size? ② 掩码填 -inf? ③ softmax dim=-1?"
    passed, first = _numeric_check(student, d["inputs"], d["outputs"], diag)
    if first is None:
        return _finish(False)

    x, out = first
    sm = _softmax_check(student)
    if sm is True:
        _ok("注意力权重每行和为 1(softmax 正确)")
    elif sm is False:
        _fail("注意力权重每行和 ≠ 1,softmax 维度可能错了(应为 dim=-1)。"); passed = False
    if _causality_check(student, x, out, x.shape[1] // 2):
        _ok("满足因果性:改变未来 token 不影响过去位置的输出")
    else:
        _fail("违反因果性:过去位置偷看到了未来!检查因果掩码 tril。"); passed = False
    return _finish(passed)


# ===========================================================================
# Chapter 03
# ===========================================================================
def check_multi_head(StudentClass, **_ignored):
    d = _data("multi_head")
    student, err = _build_and_load(StudentClass, d["config"], d["state_dict"])
    if err:
        _fail(err + "（应有 heads(ModuleList) 与 c_proj）")
        return False

    diag = ("查:① 是否让每个头 h(x) 都跑了一遍? ② 各头输出在最后一维 (dim=-1) 拼接? "
            "③ 拼完是否过了 c_proj?")
    passed, first = _numeric_check(student, d["inputs"], d["outputs"], diag)
    if first is None:
        return _finish(False)

    x, out = first
    sm = _softmax_check(student)
    if sm is True:
        _ok("注意力权重每行和为 1(softmax 正确)")
    elif sm is False:
        _fail("注意力权重每行和 ≠ 1,softmax 维度可能错了(应为 dim=-1)。"); passed = False
    if _causality_check(student, x, out, x.shape[1] // 2):
        _ok("满足因果性:改变未来 token 不影响过去位置的输出")
    else:
        _fail("违反因果性:某个头的因果掩码 tril 可能没生效。"); passed = False
    return _finish(passed)


# ===========================================================================
# Chapter 04
# ===========================================================================
def check_mlp(StudentClass, **_ignored):
    d = _data("mlp")
    student, err = _build_and_load(StudentClass, d["config"], d["state_dict"])
    if err:
        _fail(err + "（层应命名 c_fc/c_proj）")
        return False

    diag = "查:① 顺序 c_fc→GELU→c_proj? ② GELU 用 approximate='tanh'(GPT-2 用近似版)?"
    passed, _ = _numeric_check(student, d["inputs"], d["outputs"], diag)
    return _finish(passed)


# ===========================================================================
# Chapter 05
# ===========================================================================
def check_block(StudentClass, **_ignored):
    d = _data("block")
    student, err = _build_and_load(StudentClass, d["config"], d["state_dict"])
    if err:
        _fail(err + "（子模块应命名 ln_1/attn/ln_2/mlp）")
        return False

    diag = ("查:① 是否先 LayerNorm 再子层? ② 两处残差 x + ... 都加上了吗? "
            "③ attn 用 ln_1、mlp 用 ln_2?")
    passed, first = _numeric_check(student, d["inputs"], d["outputs"], diag)
    if first is None:
        return _finish(False)

    x, out = first
    if _causality_check(student, x, out, x.shape[1] // 2):
        _ok("满足因果性:改变未来 token 不影响过去位置的输出")
    else:
        _fail("违反因果性:残差/注意力接线可能有误。"); passed = False
    return _finish(passed)
