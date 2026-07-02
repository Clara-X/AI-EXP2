import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter

DATA_PATH = './mbti_2000.csv'   
OUT_DIR = './png'
os.makedirs(OUT_DIR, exist_ok=True)
RANDOM_STATE = 42


class PCA:

    def __init__(self, n_components: int = 2) -> None:
        """
        Args:
            n_components: 保留的主成分个数 (即降维后的维度数), 默认 2.
        实例属性 (调用 fit 后才有值):
            self.mean:            (n_features,) 各特征均值, 用于中心化
            self.components:      (n_components, n_features) 主成分方向, 每行一个
            self.explained_variance:        (n_components,) 各主成分对应的特征值
            self.explained_variance_ratio:  (n_components,) 各主成分方差占比
        """
        self.n_components = n_components
        self.mean = None              # (n_features,)
        self.components = None        # (n_components, n_features)
        self.explained_variance = None        # (n_components,)
        self.explained_variance_ratio = None  # (n_components,)

    def fit(self, X: np.ndarray):
        """从训练数据 X 中学习主成分方向.
        Args:
            X: (n_samples, n_features) 训练数据矩阵
        Returns:
            self  (方便链式调用)
        """
        # TODO: 实现 PCA 拟合, 从训练数据 X 学出 n_components 个主成分方向，并分别填写类中的实例属性
        X = np.asarray(X, dtype=float) # 确保输入是 numpy 数组
        self.mean = X.mean(axis=0)
        X_centered = X - self.mean

        cov = (X_centered.T @ X_centered) / (X_centered.shape[0] - 1)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]

        self.components = eigenvectors[:, :self.n_components].T
        self.explained_variance = eigenvalues[:self.n_components]
        total_variance = eigenvalues.sum()
        if total_variance > 0: # 防止除零
            self.explained_variance_ratio = self.explained_variance / total_variance # 各主成分方差占比
        else:
            self.explained_variance_ratio = np.zeros(self.n_components)

        return self

    def transform(self, X: np.ndarray):
        """将数据投影到主成分子空间."""
        X_centered = X - self.mean
        return X_centered @ self.components.T


class KMeans:

    def __init__(self, n_clusters: int = 16, max_iter: int = 100,
                 random_state: int = RANDOM_STATE) -> None:
        """
        Args:
            n_clusters:   要划分的簇数 K. 默认设为 16。
            max_iter:     最大迭代轮数, 防止无法收敛时无限循环. 默认 100.
            random_state: 随机种子, 控制初始中心选取的可重复性.
        实例属性 (调用 fit 后才会被赋值):
            self.centers: (n_clusters, n_dims) 各簇中心坐标
            self.labels:  (n_samples,)         每个点所属的簇编号 (0 ~ K-1)
        """
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.random_state = random_state
        self.centers = None
        self.labels = None


    def initialize_centers(self, points):
        """初始化 K 个簇中心.
        策略: 从 n 个样本中随机不重复地抽 K 个点, 直接作为 K 个初始中心.
        Args:
            points: (n_samples, n_dims) 待聚类的数据
        Returns:
            self.centers: (n_clusters, n_dims)
        """
        # TODO: 初始化 K 个簇中心.
        points = np.asarray(points, dtype=float)
        if self.n_clusters > len(points):
            raise ValueError('n_clusters cannot be larger than number of points')
        rng = np.random.default_rng(self.random_state) # 使用随机数生成器
        indices = rng.choice(len(points), size=self.n_clusters, replace=False)
        self.centers = points[indices].copy() # copy() 确保 centers 是独立的副本, 避免修改原始数据

        return self.centers


    def assign_points(self, points):
        """把每个点分配到离它最近的簇中心.
        Args:
            points: (n_samples, n_dims)
        Returns:
            self.labels: (n_samples,) 每个点所属的簇编号 (0 ~ K-1)
        """
        # TODO: 把每个点分配到最近的簇中心.
        points = np.asarray(points, dtype=float)
        distances = np.sum((points[:, None, :] - self.centers[None, :, :]) ** 2, axis=2)
        self.labels = np.argmin(distances, axis=1) # axis=1 表示按行取最小值的索引, 即每个点对应的最近簇中心编号

        return self.labels


    def update_centers(self, points):
        """根据当前点的分配, 更新每个簇的中心 (簇内均值)."""
        # TODO: 根据当前 self.labels 的分配, 重新计算每个簇的中心.
        points = np.asarray(points, dtype=float)
        new_centers = self.centers.copy()
        for cluster_idx in range(self.n_clusters):
            mask = self.labels == cluster_idx
            if np.any(mask):
                new_centers[cluster_idx] = points[mask].mean(axis=0) # 计算簇内均值
        self.centers = new_centers

        return self.centers


    def fit(self, points):
        """KMeans: 迭代执行 分配 -> 更新中心 直到收敛或达到 max_iter.

        Args:
            points: (n_samples, n_dims) 待聚类数据
        Returns:
            self
        """
        # TODO: 训练 KMeans, 反复执行 "分配点 -> 更新中心" 直到收敛.
        points = np.asarray(points, dtype=float)
        self.initialize_centers(points)
        for _ in range(self.max_iter):
            old_centers = self.centers.copy()
            self.assign_points(points)
            self.update_centers(points)
            if np.allclose(old_centers, self.centers): # centers 没有变化, 收敛
                break
        self.assign_points(points)

        return self


    def predict(self, points):
        """对新数据返回所属簇编号 (须先调用 fit).

        Args:
            points: (n_samples, n_dims)
        Returns:
            (n_samples,) 簇编号
        """
        return self.assign_points(points)



def load_mbti():
    data = pd.read_csv(DATA_PATH, encoding='ISO-8859-1')
    question_cols = list(data.columns[1:61])
    X = data[question_cols].values.astype(float)
    labels = data['Personality'].values
    return X, labels, question_cols


def standardize(X):
    mu = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0   # 防止除零 (常数列)
    return (X - mu) / std


def majority_vote_accuracy(clusters, true_labels):
    mapping = {}
    for c in np.unique(clusters):
        most = Counter(true_labels[clusters == c]).most_common(1)[0][0]
        mapping[c] = most
    pred = np.array([mapping[c] for c in clusters])
    acc = (pred == true_labels).mean()
    return acc, mapping

if __name__ == '__main__':
    np.random.seed(RANDOM_STATE)
    X, labels, _ = load_mbti()
    X_scaled = standardize(X)

    N_COMPONENTS = 2
    pca = PCA(n_components=N_COMPONENTS)
    pca.fit(X_scaled)
    X_pca = pca.transform(X_scaled)

    N_CLUSTERS = 16
    kmeans = KMeans(n_clusters=N_CLUSTERS, max_iter=100)
    kmeans.fit(X_pca)
    clusters = kmeans.predict(X_pca)

    #  评估 + 简单可视化
    acc, mapping = majority_vote_accuracy(clusters, labels)
    print(f'[4/4] 多数投票准确率: {acc:.4f}')
    print(f'  映射后的唯一类型数: {len(set(mapping.values()))}/{N_CLUSTERS}')

    plt.figure(figsize=(8, 6))
    plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, cmap='tab20', s=4, alpha=0.5)
    plt.title(f'PCA 2D + KMeans (K={N_CLUSTERS})  acc={acc:.3f}')
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.tight_layout()
    out_path = f'{OUT_DIR}/PCA_KMeans.png'
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f'  图已保存: {out_path}')
