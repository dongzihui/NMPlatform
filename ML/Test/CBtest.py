import numpy as np
import joblib
import sys
import os
import importlib.util
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pandas as pd

def evaluate_multioutput(y_true, y_pred, target_names=['目标1', '目标2']):
    """评估多输出回归模型"""
    print("\n" + "=" * 60)
    print("模型评估结果")
    print("=" * 60)

    n_outputs = y_true.shape[1]

    for i in range(n_outputs):
        print(f"\n{target_names[i]}:")
        print("-" * 40)

        mse = mean_squared_error(y_true[:, i], y_pred[:, i])
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true[:, i], y_pred[:, i])
        r2 = r2_score(y_true[:, i], y_pred[:, i])

        print(f"  MSE:  {mse:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  MAE:  {mae:.4f}")
        print(f"  R²:   {r2:.4f}")


def CBTest():
    # 构造目标模块的绝对路径
    module_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'Train', 'CBtrain.py'))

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
    clf = joblib.load(r'F:\liufan666\liufan666code\ML\Train\pkl\CB-afterPG.pkl')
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
    # 执行评估
    # evaluate_multioutput(y_test, y_test_pred, ['MWCO(Da)', 'Zeta电位'])
    evaluate_multioutput(y_train, y_train_pred, ['MWCO(Da)', 'Zeta电位'])

CBTest()