from operators.base_operator import PolyGraphOp
from operators.utils import adj_to_symmetric_norm, bern_adj_to_symmetric_norm


class SymLaplacianPolyGraphOp(PolyGraphOp):
    def __init__(self, conv, r=0.5):
        super(SymLaplacianPolyGraphOp, self).__init__(conv)
        self.conv = conv
        self.r = r

    def construct_adj(self, adj):
        adj = adj.tocoo()
        if self.conv == "bern": return bern_adj_to_symmetric_norm(adj, self.r)
        return adj_to_symmetric_norm(adj, self.r).tocsr()
