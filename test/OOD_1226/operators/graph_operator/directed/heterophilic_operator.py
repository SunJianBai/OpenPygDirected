from operators.base_operator import GraphOp
from operators.utils import adj_to_directed_unsymmetric_norm


class HeteGraphOp(GraphOp):
    def __init__(self, prop_steps):
        super(HeteGraphOp, self).__init__(prop_steps)

    def construct_adj(self, adj):
        adj = adj.tocoo()
        adj = adj_to_directed_unsymmetric_norm(adj)
        return adj
