from models.base_model import ComplexBaseSGModel  
from models.predictor.complex_predictor import ComplexLogisticRegression
from operators.graph_operator.directed.magnetic_laplacian_operator import MagLaplacianGraphOp 
from operators.message_operator.complex.last_message_op import ComplexLastMessageOp


class LightDiC(ComplexBaseSGModel):
    def __init__(self, data_name, r, q, prop_steps, feat_dim, edge_dim, output_dim, dropout, task_level):
        super(LightDiC, self).__init__()

        self.pre_graph_op = MagLaplacianGraphOp("LightDiC", data_name, prop_steps=prop_steps, r=r, q=q)
        self.pre_msg_op = ComplexLastMessageOp()
        self.base_model = ComplexLogisticRegression(feat_dim, edge_dim, output_dim, dropout, task_level)
