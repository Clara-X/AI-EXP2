from pathlib import Path
import csv
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'part_1'))

from DecisionTree import DecisionTreeClassifier, accuracy, load_data
from PCAKMeans import PCA, KMeans, load_mbti, majority_vote_accuracy, standardize


def run_decision_tree():
    X_train, X_test, y_train, y_test = load_data(str(ROOT / 'part_1' / 'mbti.csv'))
    configs = [
        ('continuous', 5),
        ('continuous', 8),
        ('continuous', 10),
        ('continuous', 12),
        ('continuous', 15),
        ('continuous', 20),
        ('discrete', 5),
        ('discrete', 8),
        ('discrete', 10),
    ]
    rows = []
    for feature_type, depth in configs:
        start = time.time()
        clf = DecisionTreeClassifier(max_depth=depth, feature_type=feature_type)
        clf.fit(X_train, y_train)
        train_acc = accuracy(y_train, clf.predict(X_train))
        test_acc = accuracy(y_test, clf.predict(X_test))
        rows.append({
            'feature_type': feature_type,
            'max_depth': 'None' if depth is None else depth,
            'train_acc': f'{train_acc:.6f}',
            'test_acc': f'{test_acc:.6f}',
            'seconds': f'{time.time() - start:.2f}',
        })
        print(rows[-1], flush=True)

    out = ROOT / 'results' / 'part1_decision_tree_depths.csv'
    with out.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['feature_type', 'max_depth', 'train_acc', 'test_acc', 'seconds'])
        writer.writeheader()
        writer.writerows(rows)
    print(f'wrote {out}', flush=True)


def run_pca_kmeans():
    cwd = os.getcwd()
    os.chdir(ROOT / 'part_1')
    try:
        X, labels, _ = load_mbti()
        X_scaled = standardize(X)
        pca = PCA(n_components=2).fit(X_scaled)
        X_pca = pca.transform(X_scaled)
        kmeans = KMeans(n_clusters=16, max_iter=100).fit(X_pca)
        clusters = kmeans.predict(X_pca)
        acc, mapping = majority_vote_accuracy(clusters, labels)
    finally:
        os.chdir(cwd)

    out = ROOT / 'results' / 'part1_pca_kmeans.txt'
    out.write_text(
        '\n'.join([
            f'pc1_ratio={pca.explained_variance_ratio[0]:.6f}',
            f'pc2_ratio={pca.explained_variance_ratio[1]:.6f}',
            f'ratio_sum={pca.explained_variance_ratio.sum():.6f}',
            f'majority_vote_accuracy={acc:.6f}',
            f'unique_mapped_types={len(set(mapping.values()))}/16',
        ]) + '\n',
        encoding='utf-8',
    )
    print(out.read_text(encoding='utf-8'), flush=True)


if __name__ == '__main__':
    run_decision_tree()
    run_pca_kmeans()
