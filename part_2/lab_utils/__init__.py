"""lab_utils —— 实验隐藏工具包(单元检查、可视化、完整模型骨架)。

学生在各章只需要按需 import:
    from lab_utils import check_single_head, plot_attention          # ch02
    from lab_utils import check_multi_head                           # ch03
    from lab_utils import check_mlp                                  # ch04
    from lab_utils import check_block, save_student_module           # ch05
    from lab_utils import GPT, GPTConfig                             # ch06 加载预训练

注:本工具包**不含**注意力 / FFN / Block 的参考实现(已移除,避免泄漏答案)。
判题改用预生成的标准数据 `check_data.pt`(固定权重 + 3 组输入/标准输出)做数值对拍;
级联模式下后续章节用的是学生自己保存到 student_modules.py 的版本。
"""

from .checks import check_single_head, check_multi_head, check_mlp, check_block
from .viz import plot_attention, plot_token_attention
from .model import GPT, GPTConfig, resolve_model_path
from .persist import save_student_module

__all__ = [
    "check_single_head", "check_multi_head", "check_mlp", "check_block",
    "plot_attention", "plot_token_attention", "save_student_module",
    "GPT", "GPTConfig", "resolve_model_path",
]
