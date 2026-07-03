import numpy as np
import joblib
import pandas as pd

def RandomForestPre(data):
    # 加载 model
    clf = joblib.load(r'F:\liufan666\liufan666code\ML\Train\pkl\RF.pkl')
    data_pre = clf.predict(data)
    # print("预测的结果是：",data_pre)
    return data_pre

# 单个数据预测,举个例子
# data = [[2,3,2,1,0.35,1,10,60,3,1,75.3,0,6,440,0]]
# data = np.array(data)
# data_pre = RandomForestPre(data)
# print(data_pre)