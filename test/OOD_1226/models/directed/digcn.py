from models.base_model import ProximityBaseSGModel  
from models.predictor.predictor import ProximityPprApprox2LayerGraphConvolution
from operators.graph_operator.directed.symmetrical_proximity_fastppr_operator import SymProximityFastPprApproxGraphOp 


class DiGCN(ProximityBaseSGModel):
    def __init__(self, r, ppr_alpha, feat_dim, hidden_dim, output_dim, dropout, task_level):
        super(DiGCN, self).__init__()
        
        self.naive_graph_op = SymProximityFastPprApproxGraphOp(prop_steps=None, r=r, ppr_alpha=ppr_alpha)
        self.base_model = ProximityPprApprox2LayerGraphConvolution(feat_dim=feat_dim, hidden_dim=hidden_dim, output_dim=output_dim, dropout=dropout, task_level=task_level)