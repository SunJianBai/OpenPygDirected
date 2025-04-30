import pickle
from scipy.sparse import csr_matrix
import matplotlib.pyplot as plt

# 加载 .pk 文件
file_path = "/home/ai/jyhan/benchmark/OpenPygDirected/dataset/lead_lag/raw/lead_lag/2001/trials10train_r100test_r100.pk"
with open(file_path, "rb") as file:
    data = pickle.load(file)

# 打印数据
print(data)
print(data.x.shape)  # 查看 x 的形状
print(data.A)  # 查看稀疏矩阵 A 的内容
dense_matrix = data.A.toarray()  # 转换为密集矩阵
print(dense_matrix)
plt.spy(data.A)  # 可视化稀疏矩阵的非零元素分布
plt.show()