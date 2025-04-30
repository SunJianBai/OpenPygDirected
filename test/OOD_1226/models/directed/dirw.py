from models.base_model import DiRandomWalkBaseModel
from models.predictor.predictor import DiPathLinear
from operators.random_walk_operator.directed_rw import DirectedRandomWalk


class DiRandomWalk(DiRandomWalkBaseModel):
    def __init__(self, data_name, n, feat_dim, hidden_dim, hidden_att_dim, output_dim, dropout, 
                    cof, delta, walk_len, walk_time, task_level):
        super(DiRandomWalk, self).__init__(n, data_name)
        self.walk_op = DirectedRandomWalk(n, cof, delta, walk_len, walk_time)
        self.base_model = DiPathLinear(n, feat_dim, hidden_dim, hidden_att_dim, output_dim, dropout, task_level)
