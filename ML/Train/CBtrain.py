import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor  # 如果是分类任务，使用RandomForestClassifier
from sklearn.multioutput import MultiOutputRegressor # 分类任务对应MultiOutputClassifier
from sklearn.model_selection import train_test_split
import joblib
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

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

def CBTrain(X_train, X_test, y_train, y_test):
    model = CatBoostRegressor(
        bagging_temperature=0,
        l2_leaf_reg=0.1,
        iterations=500,  # 迭代次数
        learning_rate=0.05,  # 学习率
        depth=5,  # 树深度
        loss_function='MultiRMSE',  # 多输出回归的损失函数
        eval_metric='MultiRMSE',  # 评估指标
        verbose=100,  # 每100轮打印一次
        random_seed=42,
        early_stopping_rounds=50  # 早停轮数
    )
    model.fit(
        X_train, y_train,
        eval_set=(X_test, y_test),
        use_best_model=True
    )

    # 保存模型
    joblib.dump(model, "F:\liufan666\liufan666code\ML\Train\pkl\CB-afterPG.pkl")
    return model

# 数据处理，将数据进行拆分为训练集、测试集
# X_train, X_test, y_train, y_test = getData()
# model = CBTrain(X_train, X_test, y_train, y_test)
