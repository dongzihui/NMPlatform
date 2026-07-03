import numpy as np
import joblib
import sys
import os
import importlib.util
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pandas as pd

def RandomForestTest():
    # 构造目标模块的绝对路径
    module_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'Train', 'RFtrain.py'))

    # 获取目标模块的目录
    module_dir = os.path.dirname(module_path)

    # 将目标模块的目录添加到sys.path中
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)

    # 构造模块的名称（不包含.py扩展名）
    module_name = os.path.splitext(os.path.basename(module_path))[0]

    # 使用importlib动态导入模块
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    # 导入具体的方法
    X_train, X_test, y_train, y_test = module.getData()

    # 加载 model
    clf = joblib.load(r'F:\liufan666\liufan666code\ML\Train\pkl\RF-afterPG.pkl')
    # y_test_pred = clf.predict(X_test)
    # y_test = y_test.values  # 数据格式改为ndarray
    y_train_pred = clf.predict(X_train)
    y_train = y_train.values  # 数据格式改为ndarray
    # df1 = pd.DataFrame(y_test_pred)
    # df2 = pd.DataFrame(y_test)
    df1 = pd.DataFrame(y_train_pred)
    df2 = pd.DataFrame(y_train)
    with pd.ExcelWriter('multi_sheet.xlsx') as writer:
        df1.to_excel(writer, sheet_name='Sheet1', index=False)
        df2.to_excel(writer, sheet_name='Sheet2', index=False)
    print("多个工作表已写入 multi_sheet.xlsx")

    # # 分别评估两个目标的性能
    for i in range(y_train_pred.shape[1]):
    # for i in range(y_test_pred.shape[1]):
    #     mse = mean_squared_error(y_test[:, i], y_test_pred[:, i])
    #     rmse = np.sqrt(mse)
    #     r2 = r2_score(y_test[:, i], y_test_pred[:, i])
    #     mae = mean_absolute_error(y_test[:, i], y_test_pred[:, i])
        mse = mean_squared_error(y_train[:, i], y_train_pred[:, i])
        rmse = np.sqrt(mse)
        r2 = r2_score(y_train[:, i], y_train_pred[:, i])
        mae = mean_absolute_error(y_train[:, i], y_train_pred[:, i])
        print(f"目标 {i + 1} - MSE: {mse:.4f}, rmse: {rmse:.4f}, R2: {r2:.4f}, mae: {mae:.4f}")


RandomForestTest()