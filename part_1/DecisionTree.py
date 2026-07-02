from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import numpy as np
import pandas as pd


def accuracy(y_true, y_pred):
    return sum(np.asarray(y_true) == np.asarray(y_pred)) / len(y_true)

# 可能用到的函数
def get_sorted(X, y):
    """把 X 升序排序, y 跟随重排."""
    sorted_idx = np.argsort(X)
    return X[sorted_idx], y[sorted_idx]


def entropy(y):
    """香农熵 H(Y) = -sum(p_i * log2(p_i))."""
    _, counts = np.unique(y, return_counts=True)
    probs = counts / len(y)
    return -np.sum(probs * np.log2(probs))

def information_gain(X, y, type):
    """对单个特征 X 计算信息增益.
    Args:
        X:    (n_samples,) 该特征的值
        y:    (n_samples,) 标签
        type: 'discrete' (按每个唯一值分组) 或 'continuous' (找最优阈值二叉切分)
    Returns:
        feature_ig:        信息增益 (越大越好)
        feature_threshold: 连续特征的最优阈值, 离散特征为 None
    """
    total_entropy = entropy(y)
    feature_ig = 0
    feature_threshold = None  # 只有连续属性才需要

    # TODO : 对离散特征/连续特征进行信息增益计算
    if type == 'discrete':
        # 离散特征
        weighted_entropy = 0.0
        for value in np.unique(X):
            mask = X == value
            weighted_entropy += mask.mean() * entropy(y[mask])
        feature_ig = total_entropy - weighted_entropy
    else:
        # 连续特征
        values = np.unique(X)
        if len(values) <= 1:
            return 0, None

        best_gain = -np.inf
        best_threshold = None
        thresholds = (values[:-1] + values[1:]) / 2
        for threshold in thresholds:
            left = X <= threshold
            right = ~left
            if not left.any() or not right.any():
                continue
            gain = total_entropy
            gain -= left.mean() * entropy(y[left])
            gain -= right.mean() * entropy(y[right])
            if gain > best_gain:
                best_gain = gain
                best_threshold = threshold

        if best_threshold is not None:
            feature_ig = best_gain
            feature_threshold = best_threshold

    return feature_ig, feature_threshold


class TreeNode:
    """决策树节点.
    内部节点: feature_idx 表示用第几个特征切分, splits 是子节点字典,
              连续特征 splits 形如 {'left': child, 'right': child}, threshold 不为 None,
              离散特征 splits 形如 {value0: child, value1: child, ...}, threshold 为 None.
    叶子节点: feature_idx / splits / threshold 均为 None, value 是预测的类别 (整数 id).
    """
    def __init__(self, feature_idx=None, splits=None, threshold=None, value=None):
        self.feature_idx = feature_idx
        self.splits = splits
        self.threshold = threshold  # 连续特征的划分点, 离散特征为 None
        self.value = value          # 非叶子节点此处为 None


class DecisionTreeClassifier:
    def __init__(self,
                 max_depth: int = 10,
                 min_samples_split: int = 3,
                 min_samples: int = 1,
                 feature_type: str = 'continuous',
                 ):
        """
        Args:
            max_depth:         最大树深, 防止过拟合. 越大越容易过拟合.
            min_samples_split: 节点至少有这么多样本才会继续切分, 否则当作叶子.
            min_samples:       划分得到的子集如果样本数 <= 这个阈值, 就当作叶子.
            feature_type:      把所有特征统一当作 'continuous' (二叉阈值切分)
                               还是 'discrete' (按每个唯一值多叉切分).
                               MBTI 量表 (-3 ~ 3) 是有序的, 推荐 'continuous'.
        实例属性 (调用 fit 后才会被赋值):
            self.tree:          根节点 (TreeNode), 整棵树由根节点递归引用
            self.default_class: 训练集多数类, 用作 predict 时遇到未知离散值的兜底
        """
        if feature_type not in ('continuous', 'discrete'):
            raise ValueError(
                f"feature_type must be 'continuous' or 'discrete', got {feature_type!r}"
            )
        self.tree = None
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples = min_samples
        self.feature_type = feature_type   # 控制后续信息增益的计算方式
        self.default_class = None          # 训练时填充, 用于未知值兜底

    def __feature_type(self):
        return self.feature_type

    def __best_split(self, _D, _y):
        """遍历所有特征, 找出信息增益最大的那个作为本节点的切分依据.

        Returns:
            best_feature_idx: 选中的特征下标
            best_splits:      dict, 每个分支对应一组样本的布尔索引
            best_threshold:   连续特征的最优阈值, 离散特征为 None
        """
        num_features = _D.shape[1]
        best_feature_idx = None
        best_splits = None
        best_gain = 0
        best_threshold = None

        # TODO : 遍历所有特征, 找出信息增益最大的那个作为本节点的切分依据
        for feature_idx in range(num_features):
            gain, threshold = information_gain(
                _D[:, feature_idx], # D[:, feature_idx] 是当前特征的所有样本值
                _y,
                self.__feature_type(),
            )
            if gain <= best_gain:
                continue

            if self.__feature_type() == 'continuous':
                if threshold is None:
                    continue
                splits = {
                    'left': _D[:, feature_idx] <= threshold,
                    'right': _D[:, feature_idx] > threshold,
                }
            else:
                splits = {
                    value: _D[:, feature_idx] == value
                    for value in np.unique(_D[:, feature_idx])
                }

            if any(not mask.any() for mask in splits.values()):
                continue

            best_feature_idx = feature_idx
            best_splits = splits
            best_gain = gain
            best_threshold = threshold

        return best_feature_idx, best_splits, best_threshold

    def __fit(self, X, y, depth):
        # TODO : 填写递归建树的逻辑
        majority_class = int(np.bincount(y).argmax()) # majority_class 是当前节点的多数类, 用于叶子节点的 value 或者兜底
        if ( # 样本全是同一类, 或者样本数小于 min_samples_split, 或者样本数小于等于 min_samples, 或者达到最大深度
            len(np.unique(y)) == 1
            or len(y) < self.min_samples_split
            or len(y) <= self.min_samples
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            return TreeNode(value=majority_class)

        feature_idx, splits, threshold = self.__best_split(X, y)
        if feature_idx is None or splits is None: # 没有找到合适的切分特征, 说明当前节点无法继续划分, 直接返回叶子节点
            return TreeNode(value=majority_class)

        children = {}
        for split_value, mask in splits.items():
            child_y = y[mask]
            if len(child_y) == 0: # 如果划分后某个子集没有样本, 直接返回叶子节点, 叶子节点的 value 是当前节点的多数类
                children[split_value] = TreeNode(value=majority_class)
            elif len(child_y) <= self.min_samples: # 如果划分后某个子集的样本数小于等于 min_samples, 直接返回叶子节点
                children[split_value] = TreeNode( # 叶子节点的 value 是当前子集的多数类
                    value=int(np.bincount(child_y).argmax())
                )
            else: # 如果划分后某个子集的样本数大于 min_samples, 继续递归建树
                children[split_value] = self.__fit(X[mask], child_y, depth + 1)

        node = TreeNode(
            feature_idx=feature_idx,
            splits=children,
            threshold=threshold,
        ) # 请根据当前节点的特征值和标签值，创建一个 TreeNode 对象，并返回

        return node

    def fit(self, X, y):
        """训练决策树.
        Args:
            X: (n_samples_train, n_features), 已编码为整数的特征矩阵
            y: (n_samples_train,),            已编码为整数的标签
        """
        # 1. 记录全局多数类作为 predict 时遇到未知离散值的兜底
        # 2. 调用递归建树函数 self.__fit, 把根节点保存到 self.tree
        self.default_class = int(np.bincount(y).argmax())
        self.tree = self.__fit(X, y, 0)


    def predict(self, X):
        """对一批样本做预测.
        Args:
            X: (n_samples_test, n_features)
        Returns:
            y: (n_samples_test,) 预测结果，分别对应X中的每个样本
    """
        y = []
        # TODO: 请预测 X 中每个样本的类别，返回预测结果列表 y

        # 算法步骤:
        #   for x in X:
        #     从根节点 self.tree 出发, 一路向下走到叶子, 把叶子的 value 加进 y
        #     对于离散值用 self.default_class 作为未知值兜底
        for x in X:
            node = self.tree
            while node is not None and node.value is None:
                feature_value = x[node.feature_idx]
                if node.threshold is not None:
                    branch = 'left' if feature_value <= node.threshold else 'right'
                else:
                    branch = feature_value
                node = node.splits.get(branch)

            if node is None:
                y.append(self.default_class)
            else:
                y.append(node.value)

        return y



def load_data(datapath: str = './mbti.csv'):
    df = pd.read_csv(datapath, encoding='ISO-8859-1')
    question_cols = list(df.columns[1:61])
    X = df[question_cols].values.astype(int)

    # 标签编码: 16 种 MBTI 字符串 -> 0 ~ 15
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df['Personality'].values)

    # 分层抽样, 保证训练/测试集类别比例一致
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_data('./mbti.csv')
    clf = DecisionTreeClassifier(max_depth=10, feature_type='continuous')
    clf.fit(X_train, y_train)

    y_pred_train = clf.predict(X_train)
    y_pred_test = clf.predict(X_test)
    print(f'Acc in train-dataset: {accuracy(y_train, y_pred_train):.4f}')
    print(f'Acc in test-dataset : {accuracy(y_test, y_pred_test):.4f}')
