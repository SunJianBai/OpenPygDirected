from models.base_model import IdentifyBaseSGModel  
from models.predictor.predictor import NeuralSourceTargetEncoding
from operators.graph_operator.identify_operator import IdentifyGraphOp  


class NSTE(IdentifyBaseSGModel):
    def __init__(self, nste_alpha, nste_beta, feat_dim, hidden_dim, output_dim, dropout, task_level):
        super(NSTE, self).__init__()

        self.naive_graph_op = IdentifyGraphOp()
        self.base_model = NeuralSourceTargetEncoding(alpha=nste_alpha, beta=nste_beta, 
                                                     feat_dim=feat_dim, hidden_dim=hidden_dim, output_dim=output_dim, dropout=dropout, task_level=task_level)