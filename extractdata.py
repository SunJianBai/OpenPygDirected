import numpy as np
from scipy.sparse import csr_matrix

# Step 1: 加载 .npz 文件
file_path = "/home/ai/jyhan/benchmark/OpenPygDirected/dataset/coraml/raw/cora_ml.npz"  # 替换为你的文件路径
data = np.load(file_path, allow_pickle=True)

# Step 2: 查看文件中包含的键
print("文件中包含的键：", data.files)

# Step 3: 提取关键信息
# 检查 train/valid/test 划分
if "train_mask" in data and "val_mask" in data and "test_mask" in data:
    train_mask = data["train_mask"]
    val_mask = data["val_mask"]
    test_mask = data["test_mask"]
    print(f"是否有 train/valid/test 划分：是")
    print(f"训练集大小：{np.sum(train_mask)}")
    print(f"验证集大小：{np.sum(val_mask)}")
    print(f"测试集大小：{np.sum(test_mask)}")
else:
    print("是否有 train/valid/test 划分：否")

# 提取节点数和边数
if "adjacency_matrix" in data:
    adjacency_matrix = data["adjacency_matrix"].item()  # 如果是稀疏矩阵，通常需要使用 .item()
    num_nodes = adjacency_matrix.shape[0]
    num_edges = adjacency_matrix.nnz // 2  # 非零元素数目除以 2（无向图）
    print(f"节点数：{num_nodes}")
    print(f"边数：{num_edges}")
else:
    print("未找到邻接矩阵，无法统计节点数和边数")

# 提取标签
if "labels" in data:
    labels = data["labels"]
    num_classes = len(np.unique(labels))
    print(f"是否具有标签：是")
    print(f"标签种类数：{num_classes}")
else:
    print("是否具有标签：否")

# Step 4: 查看其他字段（可选）
for key in data.files:
    print(f"{key} 的数据形状: {data[key].shape}")
print("文件中包含的键：")
for key in data.files:
    print(key)

# 查看每个键对应的数据形状和类型
print("\n每个键对应的数据详情：")
for key in data.files:
    print(f"{key}: 类型={type(data[key])}, 形状={data[key].shape if hasattr(data[key], 'shape') else '无形状'}")

adj_indices = data["adj_indices"]
adj_indptr = data["adj_indptr"]
adj_data = data["adj_data"]
adj_shape = tuple(data["adj_shape"])  # 邻接矩阵的形状

# 构建稀疏矩阵
adjacency_matrix = csr_matrix((adj_data, adj_indices, adj_indptr), shape=adj_shape)
num_nodes = adjacency_matrix.shape[0]
num_edges = adjacency_matrix.nnz // 2  # 非零元素数目除以 2（无向图）
print(f"节点数：{num_nodes}")
print(f"边数：{num_edges}")

# 打印邻接矩阵信息
print(f"邻接矩阵形状: {adjacency_matrix.shape}")
print(f"非零元素数量: {adjacency_matrix.nnz}")
# 检查是否有节点特征
if "features" in data:
    features = data["features"]
    print(f"是否具有节点特征：是")
    print(f"节点特征矩阵形状：{features.shape}")  # 通常形状为 (num_nodes, num_features)
else:
    print("是否具有节点特征：否")
# 检查邻接矩阵是否有边权重
if "adj_data" in data:
    adj_data = data["adj_data"]
    if np.all(adj_data == 1):
        print("是否具有边权重：否（所有边权重为 1）")
    else:
        print("是否具有边权重：是")
        print(f"边权重数据示例：{adj_data[:10]}")  # 打印部分边权重数据
else:
    print("是否具有边权重：无法确定，未找到邻接矩阵数据")
# 检查是否有单独存储的边权重
if "edge_weights" in data:
    edge_weights = data["edge_weights"]
    print(f"是否具有边权重：是")
    print(f"边权重数组形状：{edge_weights.shape}")
else:
    print("是否具有边权重：否")
# 查看文件中所有键的信息
print("\n每个键对应的数据详情：")
for key in data.files:
    print(f"{key}: 类型={type(data[key])}, 形状={data[key].shape if hasattr(data[key], 'shape') else '无形状'}")
    # 构建邻接矩阵
adj_shape = tuple(data["adj_shape"])
adj_data = data["adj_data"]
adj_indices = data["adj_indices"]
adj_indptr = data["adj_indptr"]

# 构建稀疏矩阵
adjacency_matrix = csr_matrix((adj_data, adj_indices, adj_indptr), shape=adj_shape)

# 检查边权重
if np.all(adj_data == 1):
    print("是否具有边权重：否（所有边权重为 1）")
else:
    print("是否具有边权重：是")
    print(f"边权重数据示例：{adj_data[:10]}")  # 打印部分边权重数据

# 打印邻接矩阵信息
print(f"邻接矩阵形状：{adjacency_matrix.shape}")
print(f"非零元素数量：{adjacency_matrix.nnz}")

