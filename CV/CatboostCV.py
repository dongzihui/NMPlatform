import pandas as pd
import numpy as np
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
import warnings

warnings.filterwarnings('ignore')


def quick_catboost_cv(file_path, target_col, n_folds=6):
    """快速CatBoost交叉验证"""

    # 1. 加载数据
    df = pd.read_excel(file_path)

    # 2. 准备特征和目标
    X = df.drop(columns=[target_col]).select_dtypes(include=[np.number]).values
    y = df[target_col].values

    # 3. 处理缺失值
    X = np.nan_to_num(X, nan=np.nanmean(X, axis=0))

    # 4. 交叉验证
    kf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    train_scores, val_scores = [], []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y), 1):
        print(f"训练第 {fold}/{n_folds} 折...")

        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # 训练模型
        model = CatBoostClassifier(
            iterations=200,
            learning_rate=0.1,
            depth=6,
            random_seed=42,
            verbose=False
        )

        model.fit(X_train, y_train)

        # 评估
        y_train_pred = model.predict(X_train)
        y_val_pred = model.predict(X_val)

        train_acc = accuracy_score(y_train, y_train_pred)
        val_acc = accuracy_score(y_val, y_val_pred)

        train_scores.append(train_acc)
        val_scores.append(val_acc)

        print(f"  训练准确率: {train_acc:.4f}, 验证准确率: {val_acc:.4f}")

    # 5. 打印结果
    print(f"\n=== 交叉验证结果 ===")
    print(f"训练集平均准确率: {np.mean(train_scores):.4f} (±{np.std(train_scores):.4f})")
    print(f"验证集平均准确率: {np.mean(val_scores):.4f} (±{np.std(val_scores):.4f})")
    print(f"过拟合程度: {np.mean(train_scores) - np.mean(val_scores):.4f}")

    return train_scores, val_scores


# 使用示例
train_scores, val_scores = quick_catboost_cv(
    file_path=r"F:\liufan666\liufan666code\Database\data1-001.xlsx",
    target_col="target",
    n_folds=8
)