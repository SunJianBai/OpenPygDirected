from models.base_model import ComplexLinearRankBaseSGModel  
from models.predictor.complex_predictor import ComplexTensor2LayerGraphConvolution
from operators.graph_operator.directed.linear_rank_magnetic_laplacian_operator import LinearRankMagLaplacianGraphOp


class MGC(ComplexLinearRankBaseSGModel):
    def __init__(self, filter_order, r, q, feat_dim, hidden_dim, output_dim, dropout, task_level):
        super(MGC, self).__init__()

        self.pre_graph_op = LinearRankMagLaplacianGraphOp(filter_order=filter_order, r=r, q=q)
        self.base_model = ComplexTensor2LayerGraphConvolution(q=q, feat_dim=feat_dim, hidden_dim=hidden_dim, output_dim=output_dim, dropout=dropout, task_level=task_level)
        