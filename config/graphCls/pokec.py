import sys
import os

import scipy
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
dataset_dir = "dataset/pokec/raw"

# 加载 .mat 文件
path = osp.join(dataset_dir, 'pokec.mat')
data = scipy.io.loadmat(path)

print("原始数据文件列表：")
for key, value in data.items():
    if key.startswith("__"):  # 忽略 MAT 文件的元数据
        continue
    print(f"{key}: {value.shape}, dtype={value.dtype}")

# 解析数据
edge_index = data['edge_index']  # 边索引 (2xE)
features = data['node_feat']  # 节点特征 (NxF)
labels = data['label'].flatten()  # 标签 (1D 数组)
nb_nodes = int(data['num_nodes'][0][0])  # 节点数量

# 解析 edge_index 为 row 和 col
row = edge_index[0]  # 边的起点
col = edge_index[1]  # 边的终点

# 假设边权重为 1（如果没有提供边权重）
edge_weight = np.ones(edge_index.shape[1])

# 计算标签类别数
nb_classes = len(np.unique(labels))

# 构造 one-hot 编码的标签
onehot_labels = np.eye(nb_classes)[labels]
adj = sp.coo_matrix((edge_weight, (row, col)), shape=(nb_nodes, nb_nodes))

# 构造 DirGraph 对象
g = DirGraph(row, col, edge_weight, edge_index, nb_nodes, nb_classes, features, labels, onehot_labels, adj)

output_path = "dataset/pokec/processed/pokec.dirgraph"
with open(output_path, 'wb') as rf:
    try:
        pkl.dump(g, rf)
    except IOError as e:
        print(e)
        exit(1)
