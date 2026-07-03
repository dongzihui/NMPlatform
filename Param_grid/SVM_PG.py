import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

# ==================== 加载数据 ====================
def getData():
    # 1. 读取Excel文件
    file_path = r'F:\liufan666\liufan666code\Database\data3.xlsx'  # 替换为你的Excel文件路径
    df = pd.read_excel(file_path, header=None)

    # 2. 划分特征和目标变量
    X = df.iloc[:, :-2]  # 所有行，所有列除了最后一列
    y1 = df.iloc[:, -2]  # 所有行，最后一列
    y2 = df.iloc[:, -1]  # 所有行，最后一列

    # 2. 数据标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 3. 划分训练集和测试集
    X_train1, X_test1, y_train1, y_test1 = train_test_split(X_scaled, y1, test_size=0.2, random_state=42)
    X_train2, X_test2, y_train2, y_test2 = train_test_split(X_scaled, y2, test_size=0.2, random_state=42)
    return X_train1, X_test1, y_train1, y_test1, X_train2, X_test2, y_train2, y_test2


# ==================== 训练函数 ====================
def train_svr(X_train, X_test, y_train, y_test):
    # 4. 创建SVM分类器
    svr = SVR()

    # 5. 最小参数网格
    param_grid = {
        'C': [0.1, 1, 10],
        'kernel': ['linear', 'rbf'],
        'epsilon': [0.01, 0.1, 0.5],
        'gamma': ['scale', 0.1]
    }

    # 6. 快速搜索
    grid_search = GridSearchCV(
        svr, param_grid, cv=3,
        scoring='r2',  # 回归使用r2
        n_jobs=-1, verbose=1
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
    train_svr(X_train1, X_test1, y_train1, y_test1)
    train_svr(X_train2, X_test2, y_train2, y_test2)

# ==================== 运行 ====================
if __name__ == "__main__":
    main()


# 最佳参数组合:
#   C: 10
#   epsilon: 0.5
#   gamma: scale
#   kernel: linear
# Fitting 3 folds for each of 36 candidates, totalling 108 fits
#
# 最佳参数组合:
#   C: 10
#   epsilon: 0.5
#   gamma: 0.1
#   kernel: rbf