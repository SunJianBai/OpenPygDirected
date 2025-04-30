import numpy as np
from operators.base_operator import GraphOp
from operators.utils import adj_to_fast_ppr_approx_symmetric_norm


class FastPprContrastiveApproxGraphOp(GraphOp):
    def __init__(self, prop_steps, r, epoch, curr_type):
        super(FastPprContrastiveApproxGraphOp, self).__init__(prop_steps)
        self.r = r
        self.epoch = epoch
        self.curr_type = curr_type
        self.adj = None
        self.val_adj = None

    def construct_adj(self,  epoch):
        if self.curr_type == 'linear':
            alpha_2 = 0.9 - 0.8 / self.epoch * epoch
        elif self.curr_type == 'exp':
            alpha_2 = 0.9 - 0.8 / (np.exp(3)-1) * (np.exp(3 * epoch / self.epoch) - 1)
        elif self.curr_type == 'log':
            alpha_2 = 0.9 - 0.8 * (1 / 3 * np.log(epoch / self.epoch + np.exp(-3)))
        elif self.curr_type == 'fixed':
            alpha_2 = 0.9
        else:
            raise NotImplementedError
        fast_ppr_approx_sym_adj_normalized_1 = adj_to_fast_ppr_approx_symmetric_norm(self.adj, self.r, 0.1)
        fast_ppr_approx_sym_adj_normalized_2 = adj_to_fast_ppr_approx_symmetric_norm(self.adj, self.r, alpha_2)
        return fast_ppr_approx_sym_adj_normalized_1, fast_ppr_approx_sym_adj_normalized_2

    def build_adj(self, adj):
        self.adj = adj.tocoo()
        self.val_adj = adj_to_fast_ppr_approx_symmetric_norm(self.adj, self.r, 0.1)
        