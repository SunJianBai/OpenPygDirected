from models.base_model import HeteBaseSGModel
from models.predictor.predictor import HeteGraphConvolution
from operators.graph_operator.directed.heterophilic_operator import HeteGraphOp


class DirGNN(HeteBaseSGModel):
    def __init__(self, feat_dim, hidden_dim, output_dim, dropout, alpha, task_level):
        super(DirGNN, self).__init__()

        self.naive_graph_op = HeteGraphOp(prop_steps=None)
        self.base_model = HeteGraphConvolution(feat_dim=feat_dim, hidden_dim=hidden_dim,
                                               output_dim=output_dim, dropout=dropout, alpha=alpha, task_level=task_level)
