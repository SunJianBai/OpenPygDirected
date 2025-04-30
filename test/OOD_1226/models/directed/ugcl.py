from models.base_model import ComplexContrastiveBaseSGModel
from models.predictor.contrastive_predictor import ComplexContrastiveGraphConvolution
from operators.graph_operator.directed.magnetic_contrastive_operator import MagContrastiveGraphOp


class UGCL(ComplexContrastiveBaseSGModel):
    def __init__(self, feat_dim, hidden_dim, output_dim, dropout, ratio, batch_size, tau, task_level):
        super(UGCL, self).__init__()

        self.naive_graph_op = MagContrastiveGraphOp(None, None, None, ratio=ratio)
        self.base_model = ComplexContrastiveGraphConvolution(feat_dim=feat_dim, hidden_dim=hidden_dim,
                                                             output_dim=output_dim, dropout=dropout, 
                                                             batch_size=batch_size, tau=tau, task_level=task_level)
