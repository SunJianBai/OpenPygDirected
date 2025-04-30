from models.base_model import ComplexBaseSGModel  
from models.predictor.complex_predictor import Complex2LayerGraphConvolution
from operators.graph_operator.directed.magnetic_laplacian_operator import MagLaplacianGraphOp 


class MagNet(ComplexBaseSGModel):
    def __init__(self, data_name, r, q, feat_dim, hidden_dim, output_dim, dropout, task_level):
        super(MagNet, self).__init__()

        self.naive_graph_op = MagLaplacianGraphOp("MagNet", data_name, prop_steps=None, r=r, q=q)
        self.base_model = Complex2LayerGraphConvolution(feat_dim=feat_dim, hidden_dim=hidden_dim, output_dim=output_dim, dropout=dropout, task_level=task_level)
