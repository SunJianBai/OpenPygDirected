import sys
import os
# 获取当前脚本的路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
# 添加 `OpenPygDirected` 目录到 Python 搜索路径
sys.path.append(project_root)
from data.base_data import DirGraph

import numpy as np
import torch
from torch_geometric.utils import remove_self_loops
import os.path as osp
from torch_geometric.utils import coalesce

import pickle as pkl
import torch
import scipy.sparse as sp
import numpy as np

from data.base_data import DirGraph
from data.utils import coomatrix_to_torch_tensor, download_to, load_data, pkl_read_file, remove_self_loops, set_spectral_adjacency_reg_features


import gzip
import pandas as pd
from torch_geometric.data import Data

# 设置数据集路径
dataset_dir = "dataset/ogbn_papers100M/raw"

# 获取所有文件
print("原始数据文件列表：")
for file in os.listdir(dataset_dir):
    print("-", file)

# 读取 data.npz
data_path = os.path.join(dataset_dir, "data.npz")
with np.load(data_path, allow_pickle=True) as data:
    print("data.npz 中的所有键:")
    for key in data.keys():
        print(f"- {key}: {data[key].shape}, dtype={data[key].dtype}")
    
    edge_index = data["edge_index"]  # (2, num_edges)
    features = data["node_feat"]  # (num_nodes, feature_dim)
    node_year = data["node_year"]  # (num_nodes, 1)

# 读取 node-label.npz
label_path = os.path.join(dataset_dir, "node-label.npz")
with np.load(label_path, allow_pickle=True) as labels:
    print("\nnode-label.npz 中的所有键:")
    for key in labels.keys():
        print(f"- {key}: {labels[key].shape}, dtype={labels[key].dtype}")
        
    labels = labels["node_label"].flatten().astype(np.int64)  # (num_nodes,)
        
        
# data.npz 中的所有键:
# - node_feat: (111059956, 128), dtype=float32
# - edge_index: (2, 1615685872), dtype=int64
# - num_nodes_list: (1,), dtype=int64
# - num_edges_list: (1,), dtype=int64
# - node_year: (111059956, 1), dtype=int64

# node-label.npz 中的所有键:
# - node_label: (111059956, 1), dtype=float32
 
# 检查 NaN 和 Inf
print("检查 `node_label` 是否有 NaN:", np.isnan(labels).sum())
print("检查 `node_label` 是否有 inf:", np.isinf(labels).sum())

# 处理 NaN
labels = np.nan_to_num(labels, nan=-1).astype(np.int64)

# 转换为 PyTorch 张量
# 使用 mmap_mode="r" 避免一次性加载整个数组到内存
data = np.load(data_path, allow_pickle=True, mmap_mode="r")

# 逐步加载 edge_index
edge_index = data["edge_index"]
num_edges = edge_index.shape[1]
batch_size = 10_000_000  # 1千万条边

edge_index_list = []
for i in range(0, num_edges, batch_size):
    batch_edges = torch.tensor(edge_index[:, i:i+batch_size], dtype=torch.long)
    edge_index_list.append(batch_edges)

# 合并为完整的 edge_index
edge_index = torch.cat(edge_index_list, dim=1)
#edge_index = torch.tensor(edge_index, dtype=torch.long)
features = torch.tensor(features, dtype=torch.float)
labels = torch.tensor(labels, dtype=torch.long)
node_year = torch.tensor(node_year, dtype=torch.long)

# 计算边权重（默认为 1）
edge_weight = torch.ones(edge_index.shape[1], dtype=torch.float)

# 去除自环
undi_edge_index = remove_self_loops(edge_index)[0]
row, col = undi_edge_index

# 计算节点数和类别数
nb_nodes = features.shape[0]
nb_classes = max(172, labels.max().item() + 1)  # 避免类别数过小

# 确保所有标签都在 [0, nb_classes-1] 范围内
labels[labels < 0] = 0

# 处理 One-Hot 编码
onehot_labels = torch.zeros(nb_nodes, nb_classes)
valid_mask = (labels >= 0) & (labels < nb_classes)
onehot_labels[valid_mask] = torch.eye(nb_classes)[labels[valid_mask]]

# 计算邻接矩阵
adj = sp.csr_matrix((edge_weight.numpy(), (row.numpy(), col.numpy())), shape=(nb_nodes, nb_nodes))

# 构造 DirGraph 对象
g = DirGraph(row, col, edge_weight, edge_index, nb_nodes, nb_classes, features, labels, onehot_labels, adj)

# 保存为 `.dirgraph` 文件
output_path = "dataset/ogbn_papers100M/processed/ogbn_papers100M.dirgraph"
with open(output_path, 'wb') as rf:
    try:
        pkl.dump(g, rf)
        print(f"\n数据已成功保存到 {output_path}")
    except IOError as e:
        print(e)
        exit(1)