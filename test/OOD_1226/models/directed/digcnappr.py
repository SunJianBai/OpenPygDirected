from models.base_model import BaseSGModel  
from models.predictor.predictor import FastPprApprox2LayerGraphConvolution
from operators.graph_operator.directed.symmetrical_fastppr_operator import SymFastPprApproxGraphOp 


class DiGCNAPPR(BaseSGModel):
    def __init__(self, r, ppr_alpha, feat_dim, hidden_dim, output_dim, dropout, task_level):
        super(DiGCNAPPR, self).__init__()

        self.naive_graph_op = SymFastPprApproxGraphOp(prop_steps=None, r=r, ppr_alpha=ppr_alpha)
        self.base_model = FastPprApprox2LayerGraphConvolution(feat_dim=feat_dim, hidden_dim=hidden_dim, output_dim=output_dim, dropout=dropout, task_level=task_level)