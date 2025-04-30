from models.base_model import BasePolyModel
from models.predictor.predictor import PolyConvolution
from operators.graph_operator.symmetrical_laplacian_poly_operator import SymLaplacianPolyGraphOp
 
 
class PolyConv(BasePolyModel):
    def __init__(self, conv, r, init_poly_coeff, poly_order, feat_dim, hidden_dim, output_dim, dropout, task_level):
        super(PolyConv, self).__init__(conv)

        self.naive_graph_op = SymLaplacianPolyGraphOp(conv=conv, r=r)
        self.base_model = PolyConvolution(conv=conv, init_poly_coeff=init_poly_coeff, poly_order=poly_order, feat_dim=feat_dim,
                                          hidden_dim=hidden_dim, output_dim=output_dim, dropout=dropout, task_level=task_level)
