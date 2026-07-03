import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.multioutput import MultiOutputRegressor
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

def XGBoostImport(model):
    # 假设你已经有了训练好的模型 regr_multirf
    # 例如：
    # regr_multirf = MultiOutputRegressor(RandomForestRegressor(n_estimators=100))
    # regr_multirf.fit(X_train, y_train)

    # 获取内部所有训练好的随机森林模型
    estimators = model.estimators_

    # 1. 查看每个目标各自的特征重要性
    print("各目标特征重要性:")
    for i, est in enumerate(estimators):
        # est 是一个 RandomForestRegressor 对象
        print(f"目标 {i + 1} 的重要性: {est.feature_importances_}")

    # 2. （可选）计算所有目标上的平均特征重要性
    # 将所有重要性数组堆叠成一个二维数组
    all_importances = np.array([est.feature_importances_ for est in estimators])
    # 计算每个特征在所有目标上的平均重要性
    mean_importances = np.mean(all_importances, axis=0)

    # 创建一个DataFrame来更好地展示
    feature_names = ['支撑层', '水相单体','水相单体浓度', '油相单体', '油相浓度', '固化温度',
                     '固化时间', 'PA层厚度', '表面粗糙度','接触角', '孔径',
                     'Zeta测试pH', '等电点', '通量','操作压力', '0Cl截留率', 'MgCl2截留率']  # 替换为你的实际特征名
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': mean_importances
    }).sort_values('importance', ascending=False)

    print("\n平均特征重要性:")
    print(importance_df)


def XGBTrain(X_train, X_test, y_train, y_test):
    # 构建多输出随机森林模型
    # 核心：使用MultiOutputRegressor包装器，它可以为每个目标训练一个独立的RF
    model = xgb.XGBRegressor(
        colsample_bytree=0.8,
        gamma=0.2,
        learning_rate=0.05,
        max_depth=7,
        n_estimators=300,
        subsample=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        verbosity=0
    )

    # 使用MultiOutputRegressor包装
    model = MultiOutputRegressor(model, n_jobs=-1)

    # 训练模型
    model.fit(X_train, y_train)

    # 保存模型
    joblib.dump(model, "F:\liufan666\liufan666code\ML\Train\pkl\XGB-afterPG.pkl")
    return model

# 数据处理，将数据进行拆分为训练集、测试集
X_train, X_test, y_train, y_test = getData()
model = XGBTrain(X_train, X_test, y_train, y_test)
XGBoostImport(model)