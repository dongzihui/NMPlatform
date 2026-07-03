from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
import pandas as pd
from catboost import Pool
from catboost import CatBoostRegressor, Pool

# 加载数据
def getData():
    # 1. 读取Excel文件
    file_path = r'F:\liufan666\liufan666code\Database\data3.xlsx'  # 替换为你的Excel文件路径
    df = pd.read_excel(file_path, header=None)

    # 2. 划分特征和目标变量
    X = df.iloc[:, :-2]  # 所有行，所有列除了最后一列
    y = df.iloc[:, [-2, -1]]  # 所有行，最后一列

    # 3. 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train, X_test, y_train, y_test

# 加载数据
X_train, X_test, y_train, y_test = getData()
print(f"\n训练集大小: {X_train.shape[0]}")
print(f"测试集大小: {X_test.shape[0]}")

# 由于CatBoost原生支持多输出回归，但GridSearchCV需要包装，这里使用循环方式更清晰
print("\n" + "="*60)
print("开始为每个输出目标进行网格搜索")
print("="*60)

best_models = []
best_params_list = []
predictions = []

param_grid = {
        'iterations': [200, 300, 500],
        'depth': [3, 5, 7, 9],
        'learning_rate': [0.005, 0.01, 0.05],
        'l2_leaf_reg': [0.1, 1, 3, 5],
        'bagging_temperature': [0, 0.5, 1]
    }

for i in range(y_train.shape[1]):
    print(f"\n{'=' * 60}")
    print(f"训练目标 {i + 1}/{y_train.shape[1]}")
    print(f"{'=' * 60}")

    # 创建CatBoost回归器
    model = CatBoostRegressor(
        random_seed=42,
        verbose=False
    )

    # 使用CatBoost原生grid_search方法
    # 注意：grid_search直接返回最佳参数字典，并自动训练最佳模型
    grid_search_result = model.grid_search(
        param_grid,
        X=X_train,
        y=y_train.iloc[:, i],
        cv=3,  # 3折交叉验证
        verbose=True,
        plot=False,
        partition_random_seed=42,
        calc_cv_statistics=True
    )

    # 获取最佳参数（此时model已更新为最佳模型）
    best_params = grid_search_result['params']
    best_params_list.append(best_params)
    best_models.append(model)

    print(f"\n目标{i + 1} 最佳参数:")
    for param, value in best_params.items():
        print(f"  {param}: {value}")

