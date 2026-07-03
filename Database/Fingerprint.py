from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.DataStructs import DiceSimilarity
# 创建一个SMILES字符串表示的分子对象
mol = Chem.MolFromSmiles('[Na]Cl')
# 计算分子的Morgan指纹，radius为2
fp = AllChem.GetMorganFingerprint(mol, 2)
# 输出结果
# print('分子的Morgan指纹：', fp)
#
# fp_fcfp = AllChem.GetMorganFingerprintAsBitVect(mol, 8, nBits=2, useFeatures=True)
# print('功能类指纹：', fp_fcfp.ToBitString())

# 计算电荷
AllChem.ComputeGasteigerCharges(mol)
charge_atm0=float(mol.GetAtomWithIdx(0).GetProp('_GasteigerCharge'))
print("the gasteigerCharge of the first atom",charge_atm0)