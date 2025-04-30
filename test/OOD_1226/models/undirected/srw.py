from models.base_model import RandomWalkBaseModel
from models.predictor.predictor import PathLinear
from operators.random_walk_operator.simple_rw import SimpleRandomWalk


class RandomWalk(RandomWalkBaseModel):
    def __init__(self, walk_time, walk_len, n, label, feat_dim, hidden_dim, output_dim, dropout, task_level):
        super(RandomWalk, self).__init__(n)
        self.walk_op = SimpleRandomWalk(walk_time, walk_len, n, label)
        self.base_model = PathLinear(n, walk_time, feat_dim, hidden_dim, output_dim, dropout, task_level)
