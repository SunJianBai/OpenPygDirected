from operators.base_operator import DichotomyGraphOp
from operators.utils import adj_to_un_in_out_dir_symmetric_norm


class DichotomyLaplacianGraphOp(DichotomyGraphOp):
    def __init__(self, prop_steps, r=0.5):
        super(DichotomyLaplacianGraphOp, self).__init__(prop_steps)
        self.r = r

    def construct_adj(self, adj):
        adj = adj.tocoo()
        un_adj_normalized, in_adj_normalized, out_adj_normalized = adj_to_un_in_out_dir_symmetric_norm(adj, self.r)
        return un_adj_normalized, in_adj_normalized, out_adj_normalized
