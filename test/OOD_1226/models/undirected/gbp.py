from models.base_model import BaseSGModel
from models.predictor.predictor import MultiLayerPerceptron
from operators.graph_operator.symmetrical_laplacian_operator import SymLaplacianGraphOp
from operators.message_operator.simple_weighted_message_op import SimpleWeightedMessageOp


class GBP(BaseSGModel):
    def __init__(self, prop_steps, r, feat_dim, output_dim, hidden_dim, num_layers, dropout, message_alpha, task_level):
        super(GBP, self).__init__()

        self.pre_graph_op = SymLaplacianGraphOp(prop_steps, r=r)
        self.pre_msg_op = SimpleWeightedMessageOp(0, prop_steps + 1, "alpha", message_alpha)
        self.base_model = MultiLayerPerceptron(feat_dim, hidden_dim, num_layers, output_dim, dropout, task_level)
        