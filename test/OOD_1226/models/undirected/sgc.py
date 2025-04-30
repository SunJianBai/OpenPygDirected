from models.base_model import BaseSGModel
from models.predictor.predictor import LogisticRegression
from operators.graph_operator.symmetrical_laplacian_operator import SymLaplacianGraphOp
from operators.message_operator.last_message_op import LastMessageOp


class SGC(BaseSGModel):
    def __init__(self, prop_steps, r, feat_dim, edge_dim, output_dim, dropout, task_level):
        super(SGC, self).__init__()
        
        self.pre_graph_op = SymLaplacianGraphOp(prop_steps, r=r)
        self.pre_msg_op = LastMessageOp()
        self.base_model = LogisticRegression(feat_dim, edge_dim, output_dim, dropout, task_level)
