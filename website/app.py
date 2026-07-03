# 开发时间：2024/10/24
# 开发人： 董紫慧

from flask import Flask, request, jsonify, send_from_directory, abort
from flask_cors import CORS
import yaml
import sys
import os
import importlib.util


# # 机器学习模型预测调用接口

# 查看元素周期表对应原子序数
def PeriodicAtomNumber(LigandConnectElement):
    element_atomic_number = {
    'H': 1, 'He': 2, 'Li': 3, 'Be': 4, 'B': 5, 'C': 6, 'N': 7,
    'O': 8, 'F': 9, 'Ne': 10, 'Na': 11, 'Mg': 12, 'Al': 13, 'Si': 14,
    'P': 15, 'S': 16, 'Cl': 17, 'Ar': 18, 'K': 19, 'Ca': 20, 'Sc': 21,
    'Ti': 22, 'V': 23, 'Cr': 24, 'Mn': 25, 'Fe': 26, 'Co': 27, 'Ni': 28,
    'Cu': 29, 'Zn': 30, 'Ga': 31, 'Ge': 32, 'As': 33, 'Se': 34, 'Br': 35,
    'Kr': 36, 'Rb': 37, 'Sr': 38, 'Y': 39, 'Zr': 40, 'Nb': 41, 'Mo': 42,
    'Tc': 43, 'Ru': 44, 'Rh': 45, 'Pd': 46, 'Ag': 47, 'Cd': 48, 'In': 49,
    'Sn': 50, 'Sb': 51, 'Te': 52, 'I': 53, 'Xe': 54, 'Cs': 55, 'Ba': 56,
    'La': 57, 'Ce': 58, 'Pr': 59, 'Nd': 60, 'Pm': 61, 'Sm': 62, 'Eu': 63,
    'Gd': 64, 'Tb': 65, 'Dy': 66, 'Ho': 67, 'Er': 68, 'Tm': 69, 'Yb': 70,
    'Lu': 71, 'Hf': 72, 'Ta': 73, 'W': 74, 'Re': 75, 'Os': 76, 'Ir': 77,
    'Pt': 78, 'Au': 79, 'Hg': 80, 'Tl': 81, 'Pb': 82, 'Bi': 83, 'Po': 84,
    'At': 85, 'Rn': 86, 'Fr': 87, 'Ra': 88, 'Ac': 89, 'Th': 90, 'Pa': 91,
    'U': 92, 'Np': 93, 'Pu': 94, 'Am': 95, 'Cm': 96, 'Bk': 97, 'Cf': 98,
    'Es': 99, 'Fm': 100, 'Md': 101, 'No': 102, 'Lr': 103, 'Rf': 104,
    'Db': 105, 'Sg': 106, 'Bh': 107, 'Hs': 108, 'Mt': 109, 'Ds': 110,
    'Rg': 111, 'Cn': 112, 'Nh': 113, 'Fl': 114, 'Mc': 115, 'Lv': 116,
    'Ts': 117, 'Og': 118
    }
    element_value = element_atomic_number[LigandConnectElement]
    return element_value

def Data_Deal(result1, result2, result3, result4, result5, result6, result7, result8,  result9, result10, result11, result12, result13,  result14,  result15,  result16,  result17):
    module_path11 = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', 'ML', 'Predict', 'XGBpredict.py'))
    module_dir11 = os.path.dirname(module_path11)
    if module_dir11 not in sys.path:
        sys.path.insert(0, module_dir11)
    module_name11 = os.path.splitext(os.path.basename(module_path11))[0]
    spec11 = importlib.util.spec_from_file_location(module_name11, module_path11)
    module11 = importlib.util.module_from_spec(spec11)
    sys.modules[module_name11] = module11
    spec11.loader.exec_module(module11)
    data = [[result1, result2, result3, result4, result5, result6, result7, result8,  result9, result10, result11, result12, result13,  result14,  result15,  result16,  result17]]
    print("data等于：")
    print(data)
    A, B = module11.XGBPre(data)
    return A, B

app = Flask(__name__)
CORS(app, origins="*")

@app.route('/', methods=['POST'])
def submit_form():
    # 原始数据
    print("==========原始数据==========")
    print(request.form)
    # 将原始数据变成字典格式
    data = request.form.to_dict()
    # 将字典数据变成list格式
    data = list(data.values())
    data = data[0]
    # 将list数据变成字符串格式
    data = str(data)
    print("==========字符串数据==========")
    print(data)
    print("==========支撑层==========")
    index1 = data.find("\r\n\r\n")
    index12 = data.find("\r\n------")
    result1 = float(data[len("\r\n\r\n")+index1:index12])
    print(result1)
    print("=========水相单体=========")
    data = data[index1 + len("\r\n\r\n"):]
    index2 = data.find("\r\n\r\n")
    result2 = data[index2 + len("\r\n\r\n"):]
    index32 = result2.find("\r\n------")
    result2 = float(result2[:index32])
    print(result2)
    print("=========水相浓度=========")
    data = data[index2 + len("\r\n\r\n"):]
    index3 = data.find("\r\n\r\n")
    result3 = data[index3 + len("\r\n\r\n"):]
    index42 = result3.find("\r\n------")
    result3 = float(result3[:index42])
    print(result3)
    print("=========油相单体=========")
    data = data[index3 + len("\r\n\r\n"):]
    index4 = data.find("\r\n\r\n")
    result4 = data[index4 + len("\r\n\r\n"):]
    index52 = result4.find("\r\n------")
    result4 = float(result4[:index52])
    print(result4)
    print("=========油相浓度=========")
    data = data[index4 + len("\r\n\r\n"):]
    index5 = data.find("\r\n\r\n")
    result5 = data[index5 + len("\r\n\r\n"):]
    index62 = result5.find("\r\n------")
    result5 = float(result5[:index62])
    print(result5)
    print("=========固化温度=========")
    data = data[index5 + len("\r\n\r\n"):]
    index6 = data.find("\r\n\r\n")
    result6 = data[index6 + len("\r\n\r\n"):]
    index72 = result6.find("\r\n------")
    result6 = float(result6[:index72])
    print(result6)
    print("=========固化时间=========")
    data = data[index6 + len("\r\n\r\n"):]
    index7 = data.find("\r\n\r\n")
    result7 = data[index7 + len("\r\n\r\n"):]
    index82 = result7.find("\r\n------")
    result7 = float(result7[:index82])
    print(result7)
    print("=========PA层厚度=========")
    data = data[index7 + len("\r\n\r\n"):]
    index8 = data.find("\r\n\r\n")
    result8 = data[index8 + len("\r\n\r\n"):]
    index92 = result8.find("\r\n------")
    result8 = float(result8[:index92])
    print(result8)
    print("=========表面粗糙度=========")
    data = data[index8 + len("\r\n\r\n"):]
    index9 = data.find("\r\n\r\n")
    result9 = data[index9 + len("\r\n\r\n"):]
    index102 = result9.find("\r\n------")
    result9 = float(result9[:index102])
    print(result9)
    print("==========接触角==========")
    data = data[index9 + len("\r\n\r\n"):]
    index10 = data.find("\r\n\r\n")
    result10 = data[index10 + len("\r\n\r\n"):]
    index112 = result10.find("\r\n------")
    result10 = float(result10[:index112])
    print(result10)
    print("==========孔径==========")
    data = data[index10 + len("\r\n\r\n"):]
    index11 = data.find("\r\n\r\n")
    result11 = data[index11 + len("\r\n\r\n"):]
    index122 = result11.find("\r\n------")
    result11 = float(result11[:index122])
    print(result11)
    print("==========Zeta测试pH==========")
    data = data[index11 + len("\r\n\r\n"):]
    index12 = data.find("\r\n\r\n")
    result12 = data[index12 + len("\r\n\r\n"):]
    index132 = result12.find("\r\n------")
    result12 = float(result12[:index132])
    print(result12)
    print("==========等电点==========")
    data = data[index12 + len("\r\n\r\n"):]
    index13 = data.find("\r\n\r\n")
    result13 = data[index13 + len("\r\n\r\n"):]
    index142 = result13.find("\r\n------")
    result13 = float(result13[:index142])
    print(result13)
    print("==========通量==========")
    data = data[index13 + len("\r\n\r\n"):]
    index14 = data.find("\r\n\r\n")
    result14 = data[index14 + len("\r\n\r\n"):]
    index152 = result14.find("\r\n------")
    result14 = float(result14[:index152])
    print(result14)
    print("==========操作压力==========")
    data = data[index14 + len("\r\n\r\n"):]
    index15 = data.find("\r\n\r\n")
    result15 = data[index15 + len("\r\n\r\n"):]
    index162 = result15.find("\r\n------")
    result15 = float(result15[:index162])
    print(result15)
    print("==========0Cl截留率==========")
    data = data[index15 + len("\r\n\r\n"):]
    index16 = data.find("\r\n\r\n")
    result16 = data[index16 + len("\r\n\r\n"):]
    index172 = result16.find("\r\n------")
    result16 = float(result16[:index172])
    print(result16)
    print("==========MgCl2截留率==========")
    data = data[index16 + len("\r\n\r\n"):]
    index17 = data.find("\r\n\r\n")
    result17 = data[index17 + len("\r\n\r\n"):]
    index172 = result17.find("\r\n------")
    result17 = result17[:index172]
    result1701 = result17[0:3]
    # result1702 = result17[4:]
    result17 = float(result1701)
    print(result17)

    # 合适的模型对数据预测的分类,数据是造的，这里需要改============
    A, B = Data_Deal(result1, result2, result3, result4, result5, result6, result7, result8,  result9, result10, result11, result12, result13,  result14,  result15,  result16,  result17)
    # 预测模型和拓扑模型间的交互,获得可下载的文件
    # module20 = DisplayModelConnect()
    #连接配体的元素序数
    # element_value = str(result11)
    # settle_element_value = '[#' + element_value + ']'
    # # 组装体展示====
    # LigandSmiles = str(result10)
    # NodeSmiles = str(result12)
    # module20.DisplayModel(data_pre, LigandSmiles, NodeSmiles, settle_element_value)

    data_pre = str(A)+'   &&&&&&&  '+str(B)
    # # 返回响应
    response = {
        'status': 'success',
        'data': {
            'MachineLearningModel': data_pre
        }
    }
    return jsonify(response)

if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)
