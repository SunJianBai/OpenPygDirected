from models.base_model import OODBaseModel
from models.predictor.predictor import OODModel
from models.undirected.lrw import LearnableRandomWalk
import torch
from models.undirected.lrwv2 import LearnableRandomWalkV2
class OOD(OODBaseModel):
    def __init__(self, args, dataset, data_name, n, feat_dim, hidden_dim, output_dim, dropout, walk_len, task_level):
        super(OOD, self).__init__(n, data_name, walk_len)
        self.args = args
        self.dataset = dataset
        self.model_load_path = "./model_files/lrw/"+data_name+"/lrw.pth"
        self.task_level = task_level
        '''
        self.walk_op = torch.load(self.model_load_path)
        self.walk_op = self.walk_op.to(0)
        '''
        self.walk_op = LearnableRandomWalkV2(data_name=self.args.data_name, n=self.dataset.y.size(0), hidden_att_dim=self.args.hidden_att_dim, 
                                 feat_dim=self.dataset.num_features, hidden_dim=self.args.hidden_dim, output_dim=self.dataset.num_node_classes, 
                                 cof=self.args.walk_cof, delta=self.args.walk_delta, walk_time=self.args.walk_time, 
                                 walk_len=self.args.walk_len, dropout=self.args.dropout, task_level=self.task_level, y=self.dataset.y)
        self.walk_op.preprocess(self.dataset.adj, self.dataset.x)
        self.walk_op.load_state_dict(torch.load(self.model_load_path))
        self.walk_op.eval()
        self.base_model = OODModel(data_name, n, feat_dim, hidden_dim, output_dim, dropout, walk_len, task_level)
