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



# 读取 npz 文件
data_path = "dataset/blog/raw/adj.npz"
with np.load(data_path, allow_pickle=True) as loader:
    print("Available keys:", loader.keys())  # 输出所有键
    for key in loader.keys():
        print(f"{key}: {loader[key].shape}, dtype={loader[key].dtype}")

    indices = loader['indices']
    indptr = loader['indptr']
    shape = loader['shape']
    values = loader['data']
adj = sp.csr_matrix((values,indices,indptr),shape=shape)

# 从稀疏矩阵中提取边信息
row,col = adj.nonzero()
print(row)
edge_weight = adj.data
# 构建 edge_index
edge_index = np.vstack((row,col))
nb_nodes = int(shape[0])
nb_classes = 1
features = torch.zeros((nb_nodes,1), dtype=torch.float)
labels = torch.zeros((nb_nodes), dtype=torch.long)
onehot_labels = torch.zeros((nb_nodes, nb_classes),dtype=torch.float).scatter_(1, labels.view(-1,1),1)

print("after:")
print("row shape:", row.shape)
print("col shape:", col.shape)
print("edge_weight shape:", edge_weight.shape)
print("edge_index shape:", edge_index.shape)
print("nb_nodes shape:", nb_nodes)
print("nb_classes shape:", nb_classes)
print("features shape:", features.shape)
print("labels shape:", labels.shape)
print("onehot_labels shape:", onehot_labels.shape)
print("adj shape:", adj.shape)

g = DirGraph(row, col, edge_weight, edge_index, nb_nodes, nb_classes, features, labels, onehot_labels, adj)
# (self, row, col, edge_weight, edge_index, nb_nodes, nb_classes, features=None, labels=None, onehot_labels = None, adj=None)
with open("dataset/blog/processed/blog.dirgraph", 'wb') as rf:
    try:
        pkl.dump(g, rf)
    except IOError as e:
        print(e)
        exit(1)