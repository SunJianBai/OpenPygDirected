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
dataset_dir = "dataset/ogbn_arxiv/raw"

# 获取所有文件
print("原始数据文件列表：")
file_list = os.listdir(dataset_dir)
for file in file_list:
    print("-", file)

# 定义一个函数来安全加载 CSV 文件并打印信息
def load_and_print_csv(file_path, dtype=None):
    """ 加载 CSV 并打印形状和数据类型 """
    try:
        data = np.loadtxt(file_path, delimiter=",", dtype=dtype)
        print(f"{osp.basename(file_path)}: {data.shape}, dtype={data.dtype}")
        return data
    except Exception as e:
        print(f"加载 {osp.basename(file_path)} 失败: {e}")
        return None

# 读取边数据（有向图）
edge_path = osp.join(dataset_dir, "edge.csv.gz")
edges = pd.read_csv(edge_path, compression="gzip", header=None).values
print(f"\nedge.csv.gz: {edges.shape}, dtype={edges.dtype}")

# 读取节点数量信息
num_node_list_path = osp.join(dataset_dir, "num-node-list.csv.gz")
num_nodes_list = load_and_print_csv(num_node_list_path, dtype=int)

# 读取节点标签
node_label_path = osp.join(dataset_dir, "node-label.csv.gz")
labels = load_and_print_csv(node_label_path, dtype=int)

# 读取边数量信息
num_edge_list_path = osp.join(dataset_dir, "num-edge-list.csv.gz")
num_edges_list = load_and_print_csv(num_edge_list_path, dtype=int)

# 读取节点特征
node_feat_path = osp.join(dataset_dir, "node-feat.csv.gz")
features = load_and_print_csv(node_feat_path, dtype=float)

# 读取节点年份信息
node_year_path = osp.join(dataset_dir, "node_year.csv.gz")
node_year = load_and_print_csv(node_year_path, dtype=int)

# 提取边的起点和终点
row, col = edges[:, 0], edges[:, 1]

# 转换为 PyTorch 张量
features = torch.tensor(features, dtype=torch.float)
labels = torch.tensor(labels, dtype=torch.long)

# 计算边权重
edge_index = torch.tensor([row, col], dtype=torch.long)
edge_weight = torch.ones(edge_index.shape[1], dtype=torch.float)

# 去除自环
undi_edge_index = remove_self_loops(edge_index)[0]
row, col = undi_edge_index

# 计算节点数和类别数
nb_nodes = features.shape[0]
nb_classes = labels.max().item() + 1

# 转换为 one-hot 编码
onehot_labels = torch.zeros(nb_nodes, nb_classes).scatter_(1, labels.view(-1, 1), 1)

# 计算邻接矩阵
adj = sp.csr_matrix((edge_weight.numpy(), (row.numpy(), col.numpy())), shape=(nb_nodes, nb_nodes))

# 构造 DirGraph 对象
g = DirGraph(row, col, edge_weight, edge_index, nb_nodes, nb_classes, features, labels, onehot_labels, adj)

# 保存为 `.dirgraph` 文件
output_path = "dataset/ogbn_arxiv/processed/ogbn_arxiv.dirgraph"
with open(output_path, 'wb') as rf:
    try:
        pkl.dump(g, rf)
        print(f"\n数据已成功保存到 {output_path}")
    except IOError as e:
        print(e)
        exit(1)
