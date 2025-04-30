from models.base_model import LearnableRandomWalkBaseModelV2
from models.predictor.predictor import LearnableRandomWalkModelV2
from operators.random_walk_operator.directed_rw import DirectedRandomWalk


class LearnableRandomWalkV2(LearnableRandomWalkBaseModelV2):
    def __init__(self, data_name, n, feat_dim, hidden_dim, hidden_att_dim, output_dim, dropout, 
                    cof, delta, walk_len, walk_time, task_level, y):
        super(LearnableRandomWalkV2, self).__init__(n, data_name, y)
        self.base_model = LearnableRandomWalkModelV2(n, feat_dim, hidden_dim, hidden_att_dim, output_dim, dropout, task_level, walk_len, self.tau)
