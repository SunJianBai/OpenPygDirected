from models.base_model import A2DUGBaseModel
from models.predictor.predictor import A2DUGGraphConvolution
from operators.graph_operator.directed.A2DUG_operator import DirectedA2DUGGraphOp

class A2DUG(A2DUGBaseModel):
    def __init__(self, r, feat_dim, hidden_dim, output_dim, num_nodes, dropout, prop_steps, task_level):
        super(A2DUG, self).__init__()
        self.num_nodes = num_nodes

        self.naive_graph_op = DirectedA2DUGGraphOp(prop_steps=prop_steps, r=r)
        self.base_model = A2DUGGraphConvolution(feat_dim=feat_dim, hidden_dim=hidden_dim, output_dim=output_dim, prop_steps=prop_steps, num_nodes=self.num_nodes, dropout=dropout)
        