from models.base_model import MixPathBaseSGModel  
from models.predictor.predictor import MixPathGraphConvolution
from operators.graph_operator.directed.mixed_path_laplacian_operator import MixPathLaplacianGraphOp


class DIMPA(MixPathBaseSGModel):
    def __init__(self, neighbor_hops, feat_dim, hidden_dim, output_dim, dropout, task_level):
        super(DIMPA, self).__init__()
        
        self.naive_graph_op = MixPathLaplacianGraphOp()
        self.base_model = MixPathGraphConvolution(neighbor_hops=neighbor_hops, feat_dim=feat_dim, hidden_dim=hidden_dim, output_dim=output_dim, dropout=dropout, task_level=task_level)