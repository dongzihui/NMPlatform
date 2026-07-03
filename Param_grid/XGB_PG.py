# 多分类版本
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb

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

# ==================== 训练函数 ====================
def train_xgboost(X_train, X_test, y_train, y_test):
    xgb_model = xgb.XGBRegressor(
        objective='reg:squarederror',  # 回归任务
        random_state=42,
        n_jobs=-1
    )

    # 5. 简化参数网格
    param_grid = {
        'n_estimators': [100, 200, 300],  # 树的数量
        'max_depth': [3, 5, 7, 9],
        'learning_rate': [0.05, 0.1, 0.2],
        'colsample_bytree': [0.6, 0.7, 0.8],
        'gamma': [0.1, 0.2, 0.3]
    }

    grid_search = GridSearchCV(
        estimator=xgb_model,
        param_grid=param_grid,
        cv=3,
        scoring='r2',
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    # 显示最佳参数
    print(f"\n最佳参数:")
    for param, value in grid_search.best_params_.items():
        print(f"  {param}: {value}")

# ==================== 主程序 ====================
def main():
    # =================================

    # 1. 加载数据
    X_train1, X_test1, y_train1, y_test1, X_train2, X_test2, y_train2, y_test2 = getData()


    # 4. 训练两个模型
    train_xgboost(X_train1, X_test1, y_train1, y_test1)
    train_xgboost(X_train2, X_test2, y_train2, y_test2)



# ==================== 运行 ====================
if __name__ == "__main__":
    main()




