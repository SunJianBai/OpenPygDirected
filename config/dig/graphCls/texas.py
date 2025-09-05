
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
import pandas as pd

from data.base_data import DirGraph
from data.utils import coomatrix_to_torch_tensor, download_to, load_data, pkl_read_file, remove_self_loops, set_spectral_adjacency_reg_features
from sklearn.preprocessing import OneHotEncoder

"""
df = pd.read_csv('dataset/epinions/raw/epinions.csv', header=None)

# 提取 row, col, edge_index
row = torch.tensor(df[0].where(df[2] == 1, df[1]).to_numpy(), dtype=torch.long)
col = torch.tensor(df[1].where(df[2] == 1, df[0]).to_numpy(), dtype=torch.long)
edge_index = torch.stack([row, col], dim=0)

# 计算 edge_weight（假设所有边权重为 1）
edge_weight = torch.ones(len(df))

# 计算 nb_nodes（假设节点编号从 0 开始）
nb_nodes = int(max(df[0].max(), df[1].max()) + 1)

# 构造邻接矩阵 adj
adj = sp.csc_matrix((np.ones(len(row)), (row, col)), shape=(nb_nodes, nb_nodes))

nb_classes = 0
features = None
labels = None
onehot_labels = None
"""

"""
data = []
edge_weight = []
edge_index = []
node_map = {}
with open('dataset/slashdot/raw/slashdot.csv', 'r') as f:
    for line in f:
        x = line.strip().split(',')
        if float(x[2]) >= 0:
            assert len(x) == 3
            a, b = x[0], x[1]
            if a not in node_map:
                node_map[a] = len(node_map)
            if b not in node_map:
                node_map[b] = len(node_map)
            a, b = node_map[a], node_map[b]
            data.append([a, b])

            edge_weight.append(float(x[2]))

edge_index = [[i[0], int(i[1])] for i in data]
edge_index = torch.tensor(edge_index, dtype=torch.long)
edge_index = edge_index.t().contiguous()
undi_edge_index = torch.unique(edge_index, dim=1)
undi_edge_index = remove_self_loops(undi_edge_index)[0]
edge_index = undi_edge_index
row, col = edge_index
edge_weight = torch.ones(len(row))
##edge_type = "UDUw"
edge_num_node = edge_index.max().item() + 1
nb_nodes = edge_num_node
features = set_spectral_adjacency_reg_features(edge_num_node, edge_index, edge_weight, 2)
labels = torch.zeros((nb_nodes,),dtype=torch.long)
nb_classes = 1
onehot_labels = torch.zeros((nb_nodes, nb_classes), dtype=torch.float).scatter (1, labels.view(-1,1),1)
adj = sp.csc_matrix(
    (edge_weight.numpy(), (edge_index[0].numpy(), edge_index[1].numpy())),
    shape=(nb_nodes, nb_nodes)
)

edges = np.loadtxt("dataset/mutag/raw/MUTAG_A.txt", dtype=int, delimiter=",")
graph_indicator = np.loadtxt("dataset/mutag/raw/MUTAG_graph_indicator.txt", dtype=int)
graph_labels = np.loadtxt("dataset/mutag/raw/MUTAG_graph_labels.txt", dtype=int)
node_labels = np.loadtxt("dataset/mutag/raw/MUTAG_node_labels.txt", dtype=int)
edge_labels = np.loadtxt("dataset/mutag/raw/MUTAG_edge_labels.txt", dtype=int)

row, col = edges[:, 0] - 1, edges[:, 1] - 1 
row = torch.tensor(row, dtype=torch.long)
col = torch.tensor(col, dtype=torch.long)
edge_index = torch.stack([row, col])
edge_weight = torch.ones(len(row))  
nb_nodes = len(graph_indicator)
labels = torch.tensor(graph_labels, dtype=torch.long)
nb_classes = len(torch.unique(labels))
modified_labels = torch.where(labels == -1, torch.tensor(0,dtype=torch.long), labels)
features = torch.tensor(node_labels, dtype=torch.long).view(-1, 1) 
edge_weight = torch.tensor(edge_labels) 
onehot_labels = torch.nn.functional.one_hot(modified_labels, num_classes=nb_classes)
adj = sp.csc_matrix((np.ones(len(row)), (row, col)), shape=(nb_nodes, nb_nodes))
adj = torch.tensor(adj.toarray(), dtype=torch.long)"""
data = np.load('dataset/wiki/raw/wiki.npz')

adj_data = data['adj_data']
adj_indices = data['adj_indices']
adj_indptr = data['adj_indptr']
adj_shape = data['adj_shape']
adj = sp.csr_matrix((adj_data, adj_indices, adj_indptr), shape=adj_shape)


row = adj_indices 
col = np.repeat(np.arange(adj_shape[0]), np.diff(adj_indptr))
edge_index = np.vstack((row, col))
edge_weight = torch.tensor(adj_data, dtype=torch.float32)

attr_data = data['attr_data']
attr_indices = data['attr_indices']
attr_indptr = data['attr_indptr']
attr_shape = data['attr_shape']
features = sp.csr_matrix((attr_data, attr_indices, attr_indptr), shape=attr_shape)


labels = data['labels']
nb_nodes = int(adj_shape[0])
nb_classes = len(np.unique(labels))
encoder = OneHotEncoder(sparse_output=False)
onehot_labels = encoder.fit_transform(labels.reshape(-1, 1))

row = torch.tensor(row, dtype=torch.long)
col = torch.tensor(col, dtype=torch.long)
edge_index = torch.tensor(edge_index, dtype=torch.long)
labels = torch.tensor(labels, dtype=torch.long)
onehot_labels = torch.tensor(onehot_labels, dtype=torch.float32)

num_edges = edge_index.shape[1]
# 打印数据摘要
print(f"节点数量：{nb_nodes}, 边数量：{num_edges}, 标签数量：{nb_classes}")




"""
g = DirGraph(row, col, edge_weight, edge_index, nb_nodes, nb_classes, features, labels, onehot_labels, adj)
# (self, row, col, edge_weight, edge_index, nb_nodes, nb_classes, features=None, labels=None, onehot_labels = None, adj=None)
with open("dataset/mutag/processed/mutag.dirgraph", 'wb') as rf:
    try:
        pkl.dump(g, rf)
    except IOError as e:
        print(e)
        exit(1)
"""