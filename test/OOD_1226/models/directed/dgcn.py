from models.base_model import DichotomyBaseSGModel  
from models.predictor.predictor import Dichotomy2LayerGraphConvolution
from operators.graph_operator.directed.dichotomy_laplacian_operator import DichotomyLaplacianGraphOp 


class DGCN(DichotomyBaseSGModel):
    def __init__(self, r, feat_dim, hidden_dim, output_dim, dropout, task_level):
        super(DGCN, self).__init__()

        self.naive_graph_op = DichotomyLaplacianGraphOp(prop_steps=None, r=r)
        self.base_model = Dichotomy2LayerGraphConvolution(feat_dim=feat_dim, hidden_dim=hidden_dim, output_dim=output_dim, dropout=dropout, task_level=task_level)
        