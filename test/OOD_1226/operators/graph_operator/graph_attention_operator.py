from operators.base_operator import GraphOp
import scipy.sparse as sp
import torch
from scipy.sparse import csr_matrix


class EdgeIndex(GraphOp):
    def __init__(self, prop_steps, r=0.5):
        super(EdgeIndex, self).__init__(prop_steps)
        self.r = r

    def construct_adj(self, adj):
        adj = adj + adj.transpose() + sp.eye(adj.shape[0])
        adj = adj.tocoo()
        row, col = torch.tensor(adj.row, dtype=torch.long), torch.tensor(adj.col, dtype=torch.long)
        edge_weight = torch.ones(len(adj.data))
        adj = csr_matrix((edge_weight.numpy(), (row.numpy(), col.numpy())), shape=(adj.shape[0], adj.shape[0]))
        return adj.nonzero()
