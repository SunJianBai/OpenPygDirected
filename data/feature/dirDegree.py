import random
import torch
from torch_geometric.data import Data
from torch_geometric.utils import degree
import sys

def node_feature_gen(pygdata):
    edge_index = pygdata.edge_index
    n = pygdata.num_nodes
    # 计算每个节点的出度和入度
    out_degree = degree(edge_index[0],n , dtype=torch.float)
    in_degree = degree(edge_index[1],n , dtype=torch.float)

    # 将出度和入度作为新的特征添加到x中
    # 这里我们假设x已经是存在的节点特征矩阵
    x = torch.cat([out_degree.view(-1, 1), in_degree.view(-1, 1)], dim=1)

    # 更新Data对象
    pygdata.x = x

