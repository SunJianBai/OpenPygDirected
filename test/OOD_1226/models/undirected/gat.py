from models.base_model import BaseAttentionModel
from models.predictor.predictor import GraphAttention
from operators.graph_operator.graph_attention_operator import EdgeIndex


class GAT(BaseAttentionModel):
    def __init__(self, r, feat_dim, hidden_dim, num_heads, output_dim, dropout, task_level):
        super(GAT, self).__init__()

        self.naive_graph_op = EdgeIndex(prop_steps=None, r=r)
        self.base_model = GraphAttention(feat_dim, hidden_dim, num_heads, output_dim, dropout, task_level)
