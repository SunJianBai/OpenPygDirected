from operators.base_operator import GraphOp
from operators.utils import adj_to_multi_ordered_symmetric_norm


class HyperbolicGraphOp(GraphOp):
    def __init__(self, prop_steps):
        super(HyperbolicGraphOp, self).__init__(prop_steps)

    def construct_adj(self, adj):
        adj = adj.tocoo()
        adj = adj_to_multi_ordered_symmetric_norm(adj)
        return adj
