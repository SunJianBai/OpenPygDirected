from models.base_model import BaseSGModel
from models.predictor.predictor import MultiLayerPerceptron
from operators.graph_operator.symmetrical_laplacian_operator import SymLaplacianGraphOp
from operators.message_operator.projected_concat_message_op import ProjectedConcatMessageOp


class SIGN(BaseSGModel):
    def __init__(self, prop_steps, r, feat_dim, output_dim, hidden_dim, num_layers, dropout, task_level):
        super(SIGN, self).__init__()

        self.pre_graph_op = SymLaplacianGraphOp(prop_steps, r=r)
        self.pre_msg_op = ProjectedConcatMessageOp(0, prop_steps + 1, feat_dim, hidden_dim, num_layers, dropout, task_level)
        self.base_model = MultiLayerPerceptron((prop_steps + 1) * hidden_dim, hidden_dim, num_layers, output_dim, dropout, task_level)
