import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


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


# ==================== 训练决策树模型 ====================
def train_decision_tree(X_train, X_test, y_train, y_test):
    """训练决策树并使用网格搜索调参"""

    # 定义决策树模型
    dt = DecisionTreeRegressor(random_state=42)

    # 定义参数网格
    param_grid = {
        'criterion': ['squared_error', 'absolute_error'],  # 分割标准
        'max_depth': [3, 5, 7, 10],  # 树的最大深度
        'min_samples_leaf': [1, 2, 4, 6, 8],  # 叶节点最小样本数
        'max_leaf_nodes': [10, 20, 50],  # 最大叶节点数
        'min_impurity_decrease': [0.0, 0.01, 0.05]  # 节点分裂的最小不纯度减少值
    }

    # 网格搜索
    grid_search = GridSearchCV(
        estimator=dt,
        param_grid=param_grid,
        cv=3,
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=0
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
#   criterion: absolute_error
#   max_depth: 10
#   max_leaf_nodes: 50
#   min_impurity_decrease: 0.0
#   min_samples_leaf: 1
#
# 最佳参数组合:
#   criterion: squared_error
#   max_depth: 10
#   max_leaf_nodes: 50
#   min_impurity_decrease: 0.0
#   min_samples_leaf: 2