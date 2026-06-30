"""
把学生在 notebook 里写好的类持久化到一个共享文件 `student_modules.py`,
供后续章节(Chapter 05 / 06)import 使用,从而实现"学生自己的代码搭成最终模型"。

用法(在对应章节通过检查后运行):
    from lab_utils import save_student_module
    save_student_module(MultiHeadAttention)

取源码的方式:优先从 IPython 的输入历史(In)里找到定义该类的那个单元
(这在 Jupyter / nbconvert 下都可靠);取不到时再退回 inspect.getsource。
"""

import os
import re

_HEADER = '''"""本文件由各章 notebook 的"保存"单元自动生成,汇集学生实现的模块,
供 Chapter 05 / 06 导入。请不要手动编辑——在对应章节改好代码后重新运行保存单元即可。
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
'''


def _source_from_ipython(name):
    """从 IPython 输入历史里找最近一个定义 `class <name>` 的单元,返回该类的源码。"""
    try:
        from IPython import get_ipython
        ip = get_ipython()
        if ip is None:
            return None
        history = ip.user_ns.get("In", [])
    except Exception:  # noqa: BLE001
        return None
    pat = re.compile(rf"^\s*class\s+{re.escape(name)}\b")
    for cell in reversed(history):
        lines = cell.splitlines()
        for i, line in enumerate(lines):
            if pat.match(line):
                return "\n".join(lines[i:]).rstrip()
    return None


def _get_source(cls):
    src = _source_from_ipython(cls.__name__)
    if src:
        return src
    import inspect
    try:
        return inspect.getsource(cls).rstrip()
    except (OSError, TypeError):
        return None


def save_student_module(cls, path="student_modules.py"):
    """把一个类的源码保存/更新到 path。返回写入的文件路径。"""
    src = _get_source(cls)
    if src is None:
        print(f"❌ 取不到 {getattr(cls, '__name__', cls)} 的源码。\n"
              f"   请确认该类是在本 notebook 的单元里定义的,并已运行过那一格。")
        return None

    name = cls.__name__
    begin, end = f"# <<<BEGIN {name}>>>", f"# <<<END {name}>>>"
    block = f"{begin}\n{src}\n{end}\n"

    if os.path.exists(path) and open(path, encoding="utf-8").read().strip():
        content = open(path, encoding="utf-8").read()
    else:
        content = _HEADER + "\n"

    pat = re.compile(re.escape(begin) + r".*?" + re.escape(end) + r"\n", re.S)
    if pat.search(content):
        content = pat.sub(block, content)           # 覆盖旧版本
    else:
        content = content.rstrip() + "\n\n" + block  # 追加新类

    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"✅ 已保存 {name} → {path}(后续章节会从这里导入你的实现)")
    return path
