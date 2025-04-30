from models.base_model import BaseSGModel
from models.predictor.predictor import ARMAGraphConv
from operators.graph_operator.symmetrical_laplacian_operator import SymLaplacianGraphOp


class ARMA(BaseSGModel):
    def __init__(self, r, poly_order, feat_dim, hidden_dim, output_dim, dropout, task_level):
        super(ARMA, self).__init__()

        self.naive_graph_op = SymLaplacianGraphOp(prop_steps=None, r=r)
        self.base_model = ARMAGraphConv(poly_order=poly_order, feat_dim=feat_dim, hidden_dim=hidden_dim, output_dim=output_dim, dropout=dropout, task_level=task_level)