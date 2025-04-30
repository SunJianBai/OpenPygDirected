from models.base_model import PprApproxContrastiveBaseSGModel
from models.predictor.contrastive_predictor import PprApproxContrastiveGraphConvolution
from models.predictor.predictor import LogisticRegression
from operators.graph_operator.directed.fastppr_contrastive_operator import FastPprContrastiveApproxGraphOp


class DiGCL(PprApproxContrastiveBaseSGModel):
    def __init__(self, r, feat_dim, hidden_dim, pro_dim, output_dim, dropout, batch_size, tau, curr_type, epoch, task_level):
        super(DiGCL, self).__init__()
        
        self.naive_graph_op = FastPprContrastiveApproxGraphOp(None, r, epoch, curr_type)
        self.base_model = PprApproxContrastiveGraphConvolution(feat_dim, hidden_dim, pro_dim, dropout, batch_size, tau)
        self.test_model = LogisticRegression(hidden_dim, hidden_dim, output_dim, dropout, task_level)
