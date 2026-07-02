# 实验 II 报告：传统机器学习 + 手搓 GPT-2 + Bonus

## 第一部分：传统机器学习

### 1. 决策树原理与实现

本题使用 60 维 MBTI 问卷得分预测 16 类人格标签。我实现的是基于信息增益的决策树。节点纯度用信息熵衡量：

$$Ent(D)=-\sum_k p_k\log_2p_k$$

离散特征按每个取值进行多叉划分，信息增益为父节点熵减去各分支熵的加权和。连续特征按阈值二分：先对当前特征的唯一取值排序，取相邻值中点作为候选阈值，遍历候选阈值并选择信息增益最大的二分点。

对照 `DecisionTree.py` 中补全的 TODO，决策树实现分成四步：`information_gain` 负责单个特征的增益计算，离散模式枚举取值形成多叉分支，连续模式枚举相邻取值中点形成二分阈值；`DecisionTreeClassifier.__best_split` 会遍历所有 60 个特征，调用 `information_gain` 找当前节点最优特征和阈值；`__fit` 递归建树，终止条件包括纯节点、样本数不足、达到 `max_depth`、没有正增益等；`predict` 从根节点按连续阈值或离散取值下行，直到叶子节点输出多数类标签，遇到未知离散取值时退回训练集多数类。关键细节是连续特征保留量表的顺序关系，离散特征则会生成更多分支，因此更容易在深树中记住训练集。

### 2. 决策树实验结果

| 特征处理 | max_depth | 训练准确率 | 测试准确率 | 用时(s) |
|---|---:|---:|---:|---:|
| continuous | 5 | 0.3747 | 0.3733 | 1.37 |
| continuous | 8 | 0.5473 | 0.5275 | 4.22 |
| continuous | 10 | 0.6675 | 0.6059 | 11.09 |
| continuous | 12 | 0.8116 | 0.6514 | 71.36 |
| continuous | 15 | 0.9540 | 0.6645 | 132.37 |
| continuous | 20 | 0.9736 | 0.6598 | 142.15 |
| discrete | 5 | 0.5983 | 0.2988 | 11.88 |
| discrete | 8 | 0.9469 | 0.2701 | 34.46 |
| discrete | 10 | 0.9469 | 0.2701 | 34.54 |

连续特征处理明显优于离散多叉处理。MBTI 得分虽然是整数，但具有顺序关系，连续二分能利用“高/低分”的相对结构；离散多叉会在一个节点上产生多个分支，树更容易快速记住训练集细节，导致训练准确率很高但测试准确率很低。

树深对欠拟合和过拟合的影响比较明显。连续特征下，`max_depth=5` 时训练准确率和测试准确率都只有约 0.37，模型容量不足，属于欠拟合；深度增至 8、10、12 后，测试准确率依次提高到 0.5275、0.6059、0.6514，说明适当增加深度能捕捉更细的人格问卷划分规律。继续增至 15 时，训练准确率达到 0.9540，测试准确率达到本次最高的 0.6645；但深度 20 时训练准确率继续升到 0.9736，测试准确率反而降到 0.6598，说明更深的树已经开始更多记忆训练集，泛化收益进入平台期并出现轻微过拟合。因此，在已测试配置中，连续特征的最佳 `max_depth` 大致出现在 15 附近；如果考虑训练时间，深度 12 的测试准确率已经接近 15，但耗时明显更低，是更折中的选择。离散特征下，深度 5 已经出现训练准确率 0.5983、测试准确率 0.2988 的明显泛化差距；深度 8 和 10 时训练准确率接近 0.95，但测试准确率降到约 0.27，说明模型基本在记忆训练集分支，过拟合严重。

### 3. PCA + KMeans 原理与实现

**PCA。** 对照 `PCAKMeans.py` 中 `PCA.fit` 的 TODO，我先把输入转成浮点数组并计算每一维特征均值，用 `X - mean` 完成中心化；随后用中心化矩阵计算协方差矩阵 `(X_centered.T @ X_centered) / (n_samples - 1)`。由于协方差矩阵是对称矩阵，使用 `np.linalg.eigh` 做特征分解，再按特征值从大到小排序，取前 `n_components=2` 个特征向量作为主成分方向，保存到 `self.components`。同时保存对应特征值 `explained_variance`，并用其除以总特征值和得到 `explained_variance_ratio`。`transform` 阶段只需复用训练得到的均值和主成分方向，计算 `(X - mean) @ components.T`，把 60 维问卷向量投影到二维空间。关键细节是 PCA 只在中心化后的数据上学习方差最大的正交方向，不使用真实 MBTI 标签，因此属于无监督降维。

**KMeans。** 对照 `KMeans` 类中的四个 TODO，我实现的是标准 Lloyd 迭代。`initialize_centers` 用固定随机种子从样本中无放回抽取 16 个点作为初始中心，保证结果可复现；`assign_points` 利用广播计算所有点到所有中心的平方欧氏距离，并用 `argmin` 得到最近簇编号；`update_centers` 按当前标签把每个簇中心更新为簇内样本均值，如果某个簇为空，则保留旧中心以避免 NaN；`fit` 将“分配样本 -> 更新中心”循环执行到 `max_iter`，并用 `np.allclose(old_centers, self.centers)` 判断中心是否收敛。最后通过助教给出的多数投票函数，把无序簇编号映射到簇内最常见的 MBTI 类型，得到可解释的聚类准确率。

### 4. PCA + KMeans 结果

| 指标 | 数值 |
|---|---:|
| PC1 方差解释比例 | 0.037958 |
| PC2 方差解释比例 | 0.036219 |
| 前两个主成分解释比例之和 | 0.074177 |
| 多数投票准确率 | 0.262000 |
| 映射后的唯一 MBTI 类型数 | 12/16 |

![PCA + KMeans 聚类可视化](part_1/png/PCA_KMeans.png)

前两个主成分只解释约 7.42% 的方差，说明 60 维问卷中的人格差异并不主要集中在两个线性方向上。KMeans 在二维 PCA 空间上多数投票准确率约 0.262，明显高于随机 1/16，但仍有限，说明低维空间中存在一定人格结构，不同 MBTI 类别仍有大量重叠。

## 第二部分：手搓 GPT-2

### 1. 模块实现说明

单头自注意力中，输入 `x` 分别经过 `query/key/value` 三个线性层得到 Q、K、V；注意力分数为 `q @ k.transpose(-2, -1) / sqrt(head_size)`；再用下三角因果掩码把未来位置填为 `-inf`，沿最后一维 softmax 得到权重，最后用权重乘 V 得到输出。

多头注意力把多个 `SingleHeadAttention` 并行作用于同一输入，把各头输出在特征维拼接，再经过 `c_proj` 输出投影。MLP 是 GPT-2 的前馈网络结构：`Linear(n_embd, 4*n_embd) -> GELU(approximate='tanh') -> Linear(4*n_embd, n_embd)`。Transformer Block 使用 pre-LN 结构：先 `ln_1 -> attn -> residual`，再 `ln_2 -> mlp -> residual`。

`part_2/notebooks/student_modules.py` 已汇总四个模块，助教检查结果全部通过：single-head、multi-head、MLP、Block 的数值对拍、softmax 归一与因果性检查均通过。

### 2. 文本生成结果

使用 GPT-2 small 预训练权重和学生实现的 Block 生成文本。`06_assemble_and_generate.ipynb` 中模型参数量输出为 124.4M。

| prompt | temperature | top_k | 生成片段 |
|---|---:|---:|---|
| Artificial intelligence will | 0.7 | 40 | Artificial intelligence will be a major focus for the next 10 years, according to an interview with Bloomberg. |
| Once upon a time | 1.0 | 80 | Once upon a time when my head screamed in pain. my brain gave out, and I looked the next way. |
| The best way to learn is | 1.2 | 20 | The best way to learn is to have a few years of experience with an industry-standard program. |

较低 temperature 的生成更稳，更容易延续常见事实性表达；较高 temperature 会增加随机性，但如果同时设置较小 `top_k`，候选集合被限制，文本仍能保持局部连贯。`top_k` 越大，模型可采样范围越广，表达更多样，但跑偏风险也更高。

### 3. 注意力可视化

`06_assemble_and_generate.ipynb` 已对 prompt `The meaning of life is` 分别输出 shallow / middle / deep 三层的平均注意力热力图。

![浅层注意力热力图](results/attention_shallow.png)

![中层注意力热力图](results/attention_middle.png)

![深层注意力热力图](results/attention_deep.png)

浅层通常更偏局部相邻 token，中间层开始整合短语结构，深层更容易聚焦到对预测下一个 token 更关键的语义词。由于 GPT-2 是自回归语言模型，图中未来 token 位置被因果掩码屏蔽，只能关注当前位置及其之前的 token。

### 4. 学习目标问答

本节回答已同步写入 `part_2/notebooks/02_self_attention.ipynb` 至 `06_assemble_and_generate.ipynb` 的开头学习目标区域。

**02 Query / Key / Value。** Query 表示当前位置要查找什么信息，Key 表示每个历史位置可被匹配的索引，Value 表示真正被加权汇聚的内容。QK 点积越大，当前位置越关注对应历史 token，对应 Value 的权重也越大。

**02 为什么除以 sqrt(d_k)。** 设 $q_i,k_i$ 各维独立，且 $\mathbb{E}[q_i]=\mathbb{E}[k_i]=0$、$\mathrm{Var}(q_i)=\mathrm{Var}(k_i)=1$。点积为 $q\cdot k=\sum_{i=1}^{d_k}q_i k_i$，其中 $\mathrm{Var}(q_i k_i)=\mathbb{E}[q_i^2]\mathbb{E}[k_i^2]=1$，所以 $\mathrm{Var}(q\cdot k)=d_k$。缩放后 $\mathrm{Var}((q\cdot k)/\sqrt{d_k})=1$，避免 softmax 输入随维度增大而过尖或饱和，使注意力 logits 和梯度更稳定。

**02 因果掩码。** 下三角矩阵只保留 `j <= i` 的位置，把未来位置填为 `-inf`，softmax 后未来 token 权重为 0，因此当前位置不能偷看未来。

**03 多头注意力。** 多个头可在不同投影子空间学习不同关注模式，例如局部依赖、长程依赖、语法关系、指代关系或关键词关联；拼接后再投影，模型可以融合互补信息，增强 token 表示能力。

**04 FFN 和激活函数。** FFN 对每个 token 独立做 `Linear(n_embd, 4*n_embd) -> GELU -> Linear(4*n_embd, n_embd)`，先升维增加表示容量，再降回模型维度。GELU 引入非线性；没有激活函数时两层线性可合并为一层，表达能力不足。

**05 残差连接与 LayerNorm。** 残差连接让子层学习输入表示的增量修正，并提供更直接的梯度传播路径，降低深层网络训练难度。LayerNorm 在每个 token 的特征维度上做归一化，使进入注意力和 FFN 的激活尺度稳定；GPT-2 的 pre-LN 结构有助于深层 Transformer 的稳定训练和推理。

**06 temperature/top_k。** `temperature` 控制 logits 缩放，低温让高概率 token 更突出，生成更稳定；高温会拉平分布，文本更多样但更容易跑偏。`top_k` 只允许概率最高的 k 个 token 参与采样，较小的 k 提高局部连贯性，较大的 k 增加表达多样性。

## Bonus：SFT vs KD

### 1. 代码实现

SFT 的 `sft_loss` 使用 teacher forcing：学生模型在 `input_ids` 和 `attention_mask` 上前向得到 logits，然后按自回归约定做移位，用 `response_mask[:, 1:]` 只保留 response token 的 NLL，最后按 mask 和归一化。

KD 的 `rollout` 使用教师模型自回归采样 response，`do_sample=True`，不使用 top-k/top-p 截断，以保留教师分布采样。`kd_loss` 在教师 rollout 序列上同时计算学生 logits 和教师 logits，二者都除以温度 T；教师分布用 softmax，学生用 log-softmax，逐 token 计算 forward KL：

$$
KL(q||p)=\sum_v q(v)(\log q(v)-\log p(v))
$$

再用 response mask 平均并乘以 `T^2`。除原始 `gpt2-xl` 教师外，我还运行了 KD-FT 设置，即使用经过任务数据适配的教师生成蒸馏目标。

### 2. 训练曲线与最终指标

| 方法 | step | Validation PPL | ROUGE-L |
|---|---:|---:|---:|
| raw gpt2-medium | 0 | 7.1236 | 0.1490 |
| SFT | 500 | 4.9849 | 0.2199 |
| KD(gpt2-xl rollout) | 500 | 7.1433 | 0.1421 |
| KD-FT(task-adapted teacher) | 500 | 5.4672 | 0.2070 |

![Bonus PPL 曲线](results/bonus_ppl_curve.png)

![Bonus ROUGE-L 对比](results/bonus_rouge_bar.png)

各方法验证 PPL 曲线如下：

| step | SFT | KD | KD-FT |
|---:|---:|---:|---:|
| 0 | 7.1236 | 7.1236 | 7.1236 |
| 100 | 5.5159 | 7.2840 | 5.8798 |
| 200 | 5.1782 | 7.1988 | 5.6329 |
| 300 | 5.1339 | 7.1194 | 5.5360 |
| 400 | 5.0901 | 6.9314 | 5.4918 |
| 500 | 4.9849 | 7.1433 | 5.4672 |

SFT 的 PPL 从 7.1236 降到 4.9849，ROUGE-L 达到 0.2199，是本次实验中最稳定、最终指标最好的方法。直接使用通用 `gpt2-xl` rollout 的 KD 没有带来收益，最终 PPL 略高于 raw，ROUGE-L 也略低；主要原因是教师自由采样的文本分布和 TinyStories 参考 response 不完全一致，学生虽然学习了教师软分布，但未必学习到评测所需的目标答案。KD-FT 明显好于普通 KD，PPL 降到 5.4672，ROUGE-L 达到 0.2070，说明教师是否贴合目标任务分布比教师参数规模本身更关键。

### 3. Bonus 思考题

**Q1 训练效率。** 按 notebook 执行元数据统计，SFT 训练 500 step 用时约 127.6 s（2.13 min）；普通 KD 训练 500 step 用时约 5137.4 s（85.62 min），SFT:KD 的实际训练耗时约为 1:40.3；KD-FT 训练 500 step 用时约 3555.2 s（59.25 min），SFT:KD-FT 约为 1:27.9。SFT 更快，因为每步只需要学生模型一次前向和一次反向；KD 每步还需要教师模型 rollout，以及教师在 rollout 序列上的前向计算。教师是 `gpt2-xl`，学生是 `gpt2-medium`，并且 rollout 是逐 token 生成，耗时显著高于 teacher forcing。

**Q2 最终效果。** 本实验中 SFT 效果最好：PPL=4.9849，ROUGE-L=0.2199。KD-FT 明显优于普通 KD，但 PPL=5.4672、ROUGE-L=0.2070，仍弱于 SFT；普通 KD 的 PPL=7.1433、ROUGE-L=0.1421，略差于 raw。这说明在单参考 ROUGE-L 与验证 PPL 上，直接拟合 ground truth response 更有效；若要让 KD 有优势，需要让教师输出与任务分布充分对齐。

**Q3 局限与改进。** 从结果看，普通 KD 的训练耗时约为 SFT 的 40.3 倍，但最终指标没有提升，说明“教师更大”不等价于“蒸馏更有效”。学生容量不足时，强行拟合教师完整分布可能浪费容量学习非关键概率细节。改进方向包括调 temperature、混合 SFT/KD loss、过滤低质量 rollout、使用任务微调教师、先 SFT 后 KD 或先 KD 后 SFT，以及只对关键 token 或高置信位置蒸馏。

**Q4 总结。** 本次 Bonus 的核心结论是：KD 不是“教师越大越好”，教师输出质量和任务对齐更重要。通用教师的开放式 rollout 可能引入噪声；任务适配后的教师能显著改善 KD，但在当前训练步数和评测设置下仍弱于直接 SFT。

## 实验产物

- Part 1 结果：`results/part1_decision_tree_depths.csv`、`results/part1_pca_kmeans.txt`、`part_1/png/PCA_KMeans.png`
- Part 2 notebook：`part_2/notebooks/02_self_attention.ipynb` 到 `part_2/notebooks/06_assemble_and_generate.ipynb`
- Part 2 汇总模块：`part_2/notebooks/student_modules.py`
- Bonus notebook：`bonus/01_sft.ipynb`、`bonus/02_kd.ipynb`、`bonus/03_summary.ipynb`
- Bonus 指标：`bonus/checkpoints/eval_sft.json`、`bonus/checkpoints/eval_kd.json`、`bonus/checkpoints/eval_kd_ft.json`
