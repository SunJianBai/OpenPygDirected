import numpy as np
import torch

from torch import Tensor
from scipy.sparse import csr_matrix
from torch_geometric.utils import to_scipy_sparse_matrix, is_undirected

class Edge:
    def __init__(self, row, col, edge_weight, edge_index):
        if (not isinstance(row, (list, np.ndarray, Tensor))) or (not isinstance(col, (list, np.ndarray, Tensor))) or (not isinstance(edge_weight, (list, np.ndarray, Tensor))):
            raise TypeError("Row, col and edge_weight must be a list, np.ndarray or Tensor!")
        self.row = row
        self.col = col
        self.edge_weight = edge_weight
        self.nb_edges = len(row)
        self.edge_index = edge_index

        # if isinstance(row, Tensor) or isinstance(col, Tensor):
        #     self.sparse_matrix = csr_matrix((edge_weight.numpy(), (row.numpy(), col.numpy())), shape=(nb_nodes, nb_nodes))
        # else:
        #     self.sparse_matrix = csr_matrix((edge_weight, (row, col)), shape=(nb_nodes, nb_nodes))

    def get_edge_index(self):
        return self.row, self.col


class Node:
    def __init__(self, nb_nodes, nb_classes, features=None, labels=None, onehot_labels = None):
        if not isinstance(nb_nodes, int):
            raise TypeError("nb_nodes must be a integer!")
        if not isinstance(nb_classes, int):
            raise TypeError("nb_classes must be a integer!")
        self.nb_nodes= nb_nodes
        self.nb_classes = nb_classes
        self.features = features
        self.labels = labels
        self.onehot_labels = onehot_labels


class DirGraph:
    def __init__(self, row, col, edge_weight, edge_index, nb_nodes, nb_classes, features=None, labels=None, onehot_labels = None, adj=None):
        self.edge = Edge(row, col, edge_weight, edge_index)
        self.node = Node(nb_nodes, nb_classes, features, labels, onehot_labels)
        self.nb_edges = self.edge.nb_edges
        self.adj = adj
        self.features = self.node.features
        # self.graph_labels
        self.labels = self.node.labels
        self.onehot_labels = self.node.onehot_labels
        self.nb_features = self.features.shape[1]
        self.nb_classes = self.node.nb_classes
        self.nb_nodes = self.node.nb_nodes
        self.edge_index = self.edge.edge_index
        self.edge_weight = self.edge.edge_weight
        # if self.y is not None:
        #     self.num_classes = self.y.max() + 1
        # else:
        #     self.num_classes = None
        self.row_sum = self.adj.sum(axis=1)
        self.node_degrees = torch.LongTensor(self.row_sum)
        if self.node_degrees.dim() > 1:
            self.node_degrees = torch.LongTensor(self.row_sum).squeeze(1)
        
    @property
    def is_directed(self) -> bool:
        return not is_undirected(self.edge_index, self.edge_weight)

    @property
    def is_weighted(self) -> bool:
        return bool(self.edge_weight.max() != self.edge_weight.min())
    # def __getitem__(self, idx):
    #     """
    #     通过索引获取图数据，返回特定图的相关数据（如特征、标签、邻接矩阵、边索引等）
    #     """
    #     graph_data = {
    #     "features": self.features[idx] if self.features is not None else None,
    #     "labels": self.labels[idx] if self.labels is not None else None,
    #     "onehot_labels": self.onehot_labels[idx] if self.onehot_labels is not None else None,
    #     "adj": self.adj[idx] if self.adj is not None else None,
    #     "edge_index": self.edge_index[:, idx] if self.edge_index is not None else None,
    #     "edge_weight": self.edge_weight[idx] if self.edge_weight is not None else None
    # }
    #     return graph_data

class DagGraph:
        def __init__(self, graph_list, graph_num, node_class, node_max, graph_class, START_TYPE = 0, END_TYPE = 1 ):
            self.g_list = graph_list
            self.g_num = graph_num
            self.n_class = node_class
            self.n_max = node_max
            self.g_class = graph_class
            self.start = START_TYPE
            self.end = END_TYPE
        
            