import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.ensemble import RandomForestRegressor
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

def train_decision_tree(X_train, X_test, y_train, y_test):
    """训练决策树并使用网格搜索调参"""

    # 定义决策树模型
    rf = RandomForestRegressor(random_state=42, n_jobs=-1)

    # 5. 设置参数网格
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 15, 20],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2']
    }

    # 6. 网格搜索
    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=3,                # 5折交叉验证
        n_jobs=-1,           # 使用所有可用的CPU核心
        verbose=1,           # 显示进度
        scoring='r2'
    )

    grid_search.fit(X_train, y_train)

    # 显示最佳参数
    print(f"\n最佳参数组合:")
    for param, value in grid_search.best_params_.items():
        print(f"  {param}: {value}")


# ==================== 主程序 ====================
def main():
    # =================================

    # 1. 加载数据
    X_train1, X_test1, y_train1, y_test1, X_train2, X_test2, y_train2, y_test2 = getData()

    # 4. 训练两个模型
    train_decision_tree(X_train1, X_test1, y_train1, y_test1)
    train_decision_tree(X_train2, X_test2, y_train2, y_test2)


# ==================== 运行 ====================
if __name__ == "__main__":
    main()

# 最佳参数组合:
#   max_depth: 20
#   max_features: sqrt
#   min_samples_leaf: 1
#   min_samples_split: 2
#   n_estimators: 100
#
# 最佳参数组合:
#   max_depth: 10
#   max_features: sqrt
#   min_samples_leaf: 1
#   min_samples_split: 2
#   n_estimators: 100