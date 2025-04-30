import random
import numpy as np
import scipy.sparse as sp

from operators.base_operator import ComplexGraphOp
from operators.utils import adj_to_directed_symmetric_mag_contrastive_norm


class MagContrastiveGraphOp(ComplexGraphOp):
    def __init__(self, model_name, data_name, prop_steps, ratio, r=0.5):
        super(MagContrastiveGraphOp, self).__init__(model_name, data_name, prop_steps, r)
        self.r = r
        self.ratio = ratio
        self.q1, self.q2 = random.sample(np.arange(0, 0.25, 0.05).tolist(),2)

    def perturb(self, adj):
        adj = adj.tocoo()
        n = len(adj.data)
        nnodes = max(max(adj.row), max(adj.col)) + 1
        idx = random.sample(list(range(n)), int(n*self.ratio))
        survive = list(set(list(range(n))).difference(set(idx)))
        new_rows = adj.col[idx]
        new_cols = adj.row[idx]
        rows = adj.row[survive]
        cols = adj.col[survive]
        row = np.append(rows, new_rows, axis=0)
        col = np.append(cols, new_cols, axis=0)
        adj = sp.coo_matrix((adj.data, (row, col)), shape=(nnodes, nnodes))
        return adj

    def construct_adj(self, adj, train_flag):
        if train_flag is not None:
            adj_1 = self.perturb(adj)
            adj_2 = self.perturb(adj)
        else:
            adj_1 = adj.tocoo()
            adj_2 = adj.tocoo()
        real_adj_normalized_1, imag_adj_normalized_1 = adj_to_directed_symmetric_mag_contrastive_norm(adj_1, self.r, self.q1)
        real_adj_normalized_2, imag_adj_normalized_2 = adj_to_directed_symmetric_mag_contrastive_norm(adj_2, self.r, self.q2)
        return real_adj_normalized_1, imag_adj_normalized_1, real_adj_normalized_2, imag_adj_normalized_2
