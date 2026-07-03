import numpy as np
import pandas as pd
from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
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

def create_svr_pipeline(kernel='linear', C=10, epsilon=0.5, gamma='scale'):
    """创建SVR管道"""
    return Pipeline([
        ('scaler', StandardScaler()),  # SVM必须做特征缩放
        ('svr', SVR(
            kernel=kernel,
            C=C,
            epsilon=epsilon,
            gamma=gamma,
            cache_size=1000  # 缓存大小(MB)
        ))
    ])

def SVMTrain(X_train, X_test, y_train, y_test):
    # 基础模型：使用RBF核
    base_svr = create_svr_pipeline(kernel='rbf', C=1.0, epsilon=0.1)

    # 使用MultiOutputRegressor包装器
    multi_output_svr = MultiOutputRegressor(base_svr, n_jobs=-1)

    multi_output_svr.fit(X_train, y_train)

    # 保存模型
    joblib.dump(multi_output_svr, "F:\liufan666\liufan666code\ML\Train\pkl\SVM-afterPG.pkl")
    return multi_output_svr

# 数据处理，将数据进行拆分为训练集、测试集
# X_train, X_test, y_train, y_test = getData()
# model = SVMTrain(X_train, X_test, y_train, y_test)
