from models.base_model import BaseSGModel
from models.predictor.predictor import GraphConvolution
from operators.graph_operator.symmetrical_laplacian_operator import SymLaplacianGraphOp


class GCN(BaseSGModel):
    def __init__(self, r, feat_dim, hidden_dim, output_dim, dropout, task_level):
        super(GCN, self).__init__()

        self.naive_graph_op = SymLaplacianGraphOp(prop_steps=None, r=r)
        self.base_model = GraphConvolution(feat_dim=feat_dim, hidden_dim=hidden_dim, output_dim=output_dim, dropout=dropout, task_level=task_level)
        