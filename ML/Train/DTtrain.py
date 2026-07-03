import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib


# 获取数据
def getData():
    # 1. 读取Excel文件
    file_path = r'F:\liufan666\liufan666code\Database\data3.xlsx'  # 替换为你的Excel文件路径
    df = pd.read_excel(file_path, header=None)

    # 2. 划分特征和目标变量
    # 假设你的Excel文件中，特征列是除了最后一列的所有列，目标变量是最后一列
    X = df.iloc[:, :-2]  # 所有行，所有列除了最后一列
    y = df.iloc[:, [-2, -1]]  # 先倒数第二，再倒数第一

    # 3. 划分训练集和测试集
    # test_size表示测试集的比例，random_state是随机种子（确保结果可重复）
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)
    return X_train, X_test, y_train, y_test


def DTTrain(X_train, X_test, y_train, y_test):
    # 构建多输出随机森林模型
    # 注意：DecisionTreeRegressor本身就支持多输出！
    model = DecisionTreeRegressor(
        criterion='absolute_error',
        max_depth=10,  # 树的最大深度
        max_leaf_nodes=50,
        min_impurity_decrease=0.0,
        min_samples_split=10,  # 内部节点再划分所需最小样本数
        min_samples_leaf=1,  # 叶节点所需最少样本数
        max_features='sqrt',  # 寻找最佳分割时考虑的特征数量
        random_state=42
    )

    # 4. 训练模型
    model.fit(X_train, y_train)

    # 保存模型
    joblib.dump(model, "F:\liufan666\liufan666code\ML\Train\pkl\DT-afterPG.pkl")
    return model

# 数据处理，将数据进行拆分为训练集、测试集
X_train, X_test, y_train, y_test = getData()
model = DTTrain(X_train, X_test, y_train, y_test)
