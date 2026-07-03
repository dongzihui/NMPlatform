import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings

warnings.filterwarnings('ignore')


# ==================== 加载数据 ====================
def getData():
    # 1. 读取Excel文件
    file_path = r'F:\liufan666\liufan666code\Database\data3.xlsx'  # 替换为你的Excel文件路径
    df = pd.read_excel(file_path, header=None)

    # 2. 划分特征和目标变量
    X = df.iloc[:, :-2]  # 所有行，所有列除了最后一列
    y1 = df.iloc[:, -1]  # 所有行，最后一列
    y2 = df.iloc[:, -2]  # 所有行，最后一列

    # 3. 划分训练集和测试集
    X_train1, X_test1, y_train1, y_test1 = train_test_split(X, y1, test_size=0.2, random_state=42)
    X_train2, X_test2, y_train2, y_test2 = train_test_split(X, y2, test_size=0.2, random_state=42)
    return X_train1, X_test1, y_train1, y_test1, X_train2, X_test2, y_train2, y_test2

# ==================== 训练GBR模型 ====================
def train_gbr_model(X_train, X_test, y_train, y_test):
    """训练Gradient Boosting Regressor并使用网格搜索调参"""

    # 定义GBR模型
    gbr = GradientBoostingRegressor(random_state=42)

    # 定义参数网格
    param_grid = {
        'n_estimators': [50, 100, 150],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.05, 0.1],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }

    # 网格搜索
    grid_search = GridSearchCV(
        estimator=gbr,
        param_grid=param_grid,
        cv=3,
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=1
    )

    print(f"\n{'=' * 60}")
    print(f"{'=' * 60}")

    grid_search.fit(X_train, y_train)

    # 显示最佳参数
    print(f"\n★ 最佳参数组合:")
    for param, value in grid_search.best_params_.items():
        print(f"   {param}: {value}")



# ==================== 主程序 ====================
def main():
    # ========== 请修改以下配置 ==========

    # 1. 加载数据
    X_train1, X_test1, y_train1, y_test1, X_train2, X_test2, y_train2, y_test2 = getData()


    # 4. 训练两个模型
    train_gbr_model(X_train1, X_test1, y_train1, y_test1)
    train_gbr_model(X_train2, X_test2, y_train2, y_test2)


# ==================== 运行 ====================
if __name__ == "__main__":
    main()

# ★ 最佳参数组合:倒数第一
#    learning_rate: 0.1
#    max_depth: 5
#    min_samples_leaf: 1
#    min_samples_split: 10
#    n_estimators: 150
#
# ============================================================
# ============================================================
# Fitting 3 folds for each of 243 candidates, totalling 729 fits
#
# ★ 最佳参数组合:
#    learning_rate: 0.1
#    max_depth: 7
#    min_samples_leaf: 4
#    min_samples_split: 2
#    n_estimators: 150