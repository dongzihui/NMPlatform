import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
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


def GBRTrain(X_train, X_test, y_train, y_test):
    # 构建多输出随机森林模型
    # 核心：使用MultiOutputRegressor包装器，它可以为每个目标训练一个独立的RF
    model = GradientBoostingRegressor(
        n_estimators=150,  # 弱学习器数量
        max_depth=7,  # 树的最大深度
        learning_rate=0.1,  # 学习率
        subsample=0.8,  # 子采样比例
        min_samples_split=2,  # 内部节点分裂所需最小样本数
        min_samples_leaf=4,  # 叶节点最小样本数
        max_features='sqrt',  # 最大特征数
        loss='squared_error',  # 损失函数
        random_state=42
    )

    # 使用MultiOutputRegressor包装
    model = MultiOutputRegressor(model, n_jobs=-1)

    # 训练模型
    model.fit(X_train, y_train)

    # 保存模型
    joblib.dump(model, "F:\liufan666\liufan666code\ML\Train\pkl\GBR-afterPG.pkl")
    return model

# 数据处理，将数据进行拆分为训练集、测试集
# X_train, X_test, y_train, y_test = getData()
# model = GBRTrain(X_train, X_test, y_train, y_test)
