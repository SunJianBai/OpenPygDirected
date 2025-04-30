from models.base_model import HyperbolicBaseSGModel
from models.predictor.predictor import HyperbolicGraphConvolution
from operators.graph_operator.directed.hyperbolic_operator import HyperbolicGraphOp


class D_HYPR(HyperbolicBaseSGModel):
    def __init__(self, in_features, hidden_dim, out_features, proximity, dropout, task_level):
        super(D_HYPR, self).__init__()

        self.naive_graph_op = HyperbolicGraphOp(prop_steps=None)
        self.base_model = HyperbolicGraphConvolution(feat_dim=in_features, hidden_dim=hidden_dim,
                                                     output_dim=out_features, proximity=proximity,
                                                     dropout=dropout, task_level=task_level)
