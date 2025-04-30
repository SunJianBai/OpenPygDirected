from operators.base_operator import A2DUGGraphOp
from operators.utils import adj_to_directed_A2DUG_norm


class DirectedA2DUGGraphOp(A2DUGGraphOp):
    def __init__(self, prop_steps, r=0.5):
        super(DirectedA2DUGGraphOp, self).__init__(prop_steps, r)
        self.r = r

    def construct_adj(self, adj):
        adj = adj.tocoo()
        un_norm, a_norm, at_norm = adj_to_directed_A2DUG_norm(adj, self.r)
        return un_norm, a_norm, at_norm
    