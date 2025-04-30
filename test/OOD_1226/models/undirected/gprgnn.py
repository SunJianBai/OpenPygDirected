from models.base_model import BaseSGModel
from models.predictor.predictor import GeneralizedPageRank
from operators.graph_operator.symmetrical_laplacian_operator import SymLaplacianGraphOp
 
 
class GPRGNN(BaseSGModel):
    def __init__(self, r, gpr_alpha, poly_order, feat_dim, hidden_dim, output_dim, dropout, task_level):
        super(GPRGNN, self).__init__()

        self.naive_graph_op = SymLaplacianGraphOp(prop_steps=None, r=r)
        self.base_model = GeneralizedPageRank(gpr_alpha=gpr_alpha, poly_order=poly_order,
                                              feat_dim=feat_dim, hidden_dim=hidden_dim, output_dim=output_dim, dropout=dropout, task_level=task_level)