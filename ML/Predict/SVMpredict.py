import numpy as np
import joblib
import pandas as pd

def SVMPre(data):
    # 加载 model
    clf = joblib.load(r'F:\liufan666\liufan666code\ML\Train\pkl\SVM.pkl')
    data_pre = clf.predict(data)
    # print("预测的结果是：",data_pre)
    return data_pre

# # 单个数据预测,举个例子
# data = [[0., 0., 4., 14., 14., 4., 0., 0., 0., 0., 15., 10., 10., 13., 0., 0., 0., 5.
#             , 15., 0., 2., 15., 6., 0., 0., 4., 13., 0., 0., 14., 8., 0., 0., 6., 9., 0.
#             , 0., 12., 7., 0., 0., 3., 14., 1., 0., 12., 5., 0., 0., 0., 12., 9., 6., 15.
#             , 2., 0., 0., 0., 3., 14., 14., 6., 0., 0.]]
# data = np.array(data)
# data_pre = SVMPre(data)