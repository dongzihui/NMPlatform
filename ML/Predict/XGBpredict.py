import numpy as np
import joblib
import pandas as pd

def XGBPre(data):
    # 加载 model
    clf = joblib.load(r'F:\liufan666\liufan666code\ML\Train\pkl\XGB.pkl')
    data_pre = clf.predict(data)
    # print("预测的结果是：",data_pre)
    A = data_pre[0][0]
    B = data_pre[0][1]
    return A, B

# data = [[1,1,0.05,1,0.01,60,30,60,27.53,34.7,0.45,7,5.5,52,4,90,95]]
# data = np.array(data)
# A, B = XGBPre(data)
# print(A, B)

# 批量化处理预测数据
# 西北大学韩英锋课题组董紫慧编写此代码
# 读取Excel文件
file_path = r'preData\30pre.xlsx'  # 替换为你的Excel文件路径，例子

df = pd.read_excel(file_path, header=None)  # 如果没有列标题，使用header=None
# 检查DataFrame是否有至少一列数据
if df.shape[1] < 1:
    raise ValueError("Excel文件中至少需要有一列数据。")
# 确保DataFrame有足够的列来存储输出（如果没有，则添加空列）
while df.shape[1] < 6:
    df[df.shape[1]] = ''  # 或者使用NaN，取决于你的需求：df[df.shape[1]] = pd.NA（对于pandas >= 1.0.0）
rows = df.values
# 遍历第一列的每个元素，进行处理，并将输出写入相应的列
# for index, input_value in enumerate(df.iloc[:, 0]):
index = 0
pre_result = []
# probabilities_result = []
# data = np.array(data)
# data_pre = CatboostPre(data)
# print(data_pre)
# probabilities = get_all_types_of_probabilities(data)
# print(probabilities)
for row in rows:
    data = [row]
    data = np.array(data)
    pre_data = XGBPre(data)
    pre_result.append(pre_data)
    # probabilities_result.append(probabilities)
    # print(probabilities)
# 将修改后的数据写回到Excel文件（可以指定一个新的文件名以避免覆盖原文件）
output_file_path = 'preData\After.xlsx'  # 替换为你想要保存的文件路径,需要保障之前没有这个文件
df_TDA = pd.DataFrame(pre_result)
df_TDA.to_excel(output_file_path, index=False, header=False)  # 如果没有列标题，使用header=False
print("处理完成，结果已写入新的Excel文件。")