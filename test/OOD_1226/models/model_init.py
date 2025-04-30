from models.undirected.gcn import GCN
from models.undirected.gat import GAT
from models.undirected.sgc import SGC
from models.undirected.gbp import GBP
from models.undirected.nafs import NAFS
from models.undirected.sign import SIGN
from models.undirected.ssgc import SSGC
from models.undirected.amra import ARMA
from models.undirected.gamlp import GAMLP
from models.undirected.gprgnn import GPRGNN
from models.undirected.polyconv import PolyConv
from models.undirected.srw import RandomWalk

from models.directed.mgc import MGC
from models.directed.nste import NSTE
from models.directed.dgcn import DGCN
from models.directed.dimpa import DIMPA
from models.directed.digcn import DiGCN
from models.directed.magnet import MagNet
from models.directed.digcnib import DiGCNIB
from models.directed.digcnappr import DiGCNAPPR
from models.directed.dirgnn import DirGNN
from models.directed.dhypr import D_HYPR
from models.directed.ugcl import UGCL
from models.directed.digcl import DiGCL
from models.directed.a2dug import A2DUG
from models.directed.lightdic import LightDiC
from models.directed.dirw import DiRandomWalk
from models.directed.map import MAP
from models.directed.mapplus import MAPplus
from models.undirected.lrw import LearnableRandomWalk
from models.undirected.lrwv2 import LearnableRandomWalkV2
from models.undirected.ood import OOD
from models.undirected.canet import CaNet
import torch

class ModelZoo:
    def __init__(self, logger, args, dataset, num_nodes, feat_dim, output_dim, label, test_idx, task_level):
        super(ModelZoo, self).__init__()
        self.logger = logger
        self.args = args
        self.feat_dim = feat_dim
        self.output_dim = output_dim
        self.num_nodes = num_nodes
        self.task_level = task_level
        self.label = label
        self.device  = torch.device('cuda:{}'.format(args.gpu_id) if (args.use_cuda and torch.cuda.is_available()) else 'cpu')
        self.test_idx = test_idx
        self.q = self.args.edge_q if self.task_level == "edge" else self.args.node_q
        self.dataset = dataset
        self.log_model()

    def log_model(self):
        if self.args.model_name == "gcn":
            self.logger.info(f"model: {self.args.model_name}, r: {self.args.r}, hidden_dim: {self.args.hidden_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "gat":
            self.logger.info(f"model: {self.args.model_name}, num_heads: {self.args.num_heads}, r: {self.args.r}, hidden_dim: {self.args.hidden_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "sgc":
            self.logger.info(f"model: {self.args.model_name}, prop_steps: {self.args.prop_steps}, r: {self.args.r}")
        elif self.args.model_name == "ssgc":
            self.logger.info(f"model: {self.args.model_name}, prop_steps: {self.args.prop_steps}, r: {self.args.r}")
        elif self.args.model_name == "nafs":
            self.logger.info(f"model: {self.args.model_name}, prop_steps: {self.args.prop_steps}, r: {self.args.r}")
        elif self.args.model_name == "sign":
            self.logger.info(f"model: {self.args.model_name}, prop_steps: {self.args.prop_steps}, r: {self.args.r}, hidden_dim: {self.args.hidden_dim}, num_layers: {self.args.num_layers}, dropout: {self.args.dropout}")
        elif self.args.model_name == "gbp":
            self.logger.info(f"model: {self.args.model_name}, prop_steps: {self.args.prop_steps}, r: {self.args.r}, hidden_dim: {self.args.hidden_dim}, num_layers: {self.args.num_layers}, dropout: {self.args.dropout}, message_alpha: {self.args.message_alpha}")
        elif self.args.model_name == "gamlp":
            self.logger.info(f"model: {self.args.model_name}, prop_steps: {self.args.prop_steps}, r: {self.args.r}, hidden_dim: {self.args.hidden_dim}, num_layers: {self.args.num_layers}, dropout: {self.args.dropout}")
        elif self.args.model_name == "arma":
            self.logger.info(f"model: {self.args.model_name}, poly_order: {self.args.poly_order}, r: {self.args.r}, hidden_dim: {self.args.hidden_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "powerconv":
            self.logger.info(f"model: {self.args.model_name}, init_poly_coeff: {self.args.init_poly_coeff}, poly_order: {self.args.poly_order}, r: {self.args.r}, hidden_dim: {self.args.hidden_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "legendconv":
            self.logger.info(f"model: {self.args.model_name}, init_poly_coeff: {self.args.init_poly_coeff}, poly_order: {self.args.poly_order}, r: {self.args.r}, hidden_dim: {self.args.hidden_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "chebyconv":
            self.logger.info(f"model: {self.args.model_name}, init_poly_coeff: {self.args.init_poly_coeff}, poly_order: {self.args.poly_order}, r: {self.args.r}, hidden_dim: {self.args.hidden_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "gprgnn":
            self.logger.info(f"model: {self.args.model_name}, gpr_alpha: {self.args.gpr_alpha}, poly_order: {self.args.poly_order}, r: {self.args.r}, hidden_dim: {self.args.hidden_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "bernnet":
            self.logger.info(f"model: {self.args.model_name}, init_poly_coeff: {self.args.init_poly_coeff}, poly_order: {self.args.poly_order}, r: {self.args.r}, hidden_dim: {self.args.hidden_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "jacobiconv":
            self.logger.info(f"model: {self.args.model_name}, init_poly_coeff: {self.args.init_poly_coeff}, poly_order: {self.args.poly_order}, r: {self.args.r}, hidden_dim: {self.args.hidden_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "magnet":
            self.logger.info(f"model: {self.args.model_name}, r: {self.args.r}, q: {self.q}, hidden_dim: {self.args.hidden_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "dgcn":
            self.logger.info(f"model: {self.args.model_name}, r: {self.args.r}, hidden_dim: {self.args.hidden_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "digcn":
            self.logger.info(f"model: {self.args.model_name}, ppr_alpha: {self.args.ppr_alpha}, r: {self.args.r}, hidden_dim: {self.args.hidden_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "digcnappr":
            self.logger.info(f"model: {self.args.model_name}, ppr_alpha: {self.args.ppr_alpha}, r: {self.args.r}, hidden_dim: {self.args.hidden_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "digcnib":
            self.logger.info(f"model: {self.args.model_name}, ppr_alpha: {self.args.ppr_alpha}, r: {self.args.r}, hidden_dim: {self.args.hidden_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "dimpa":
            self.logger.info(f"model: {self.args.model_name}, neighbor_hops: {self.args.neighbor_hops}, hidden_dim: {self.args.hidden_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "mgc":
            self.logger.info(f"model: {self.args.model_name}, r: {self.args.r}, q: {self.q}, filter_order: {self.args.filter_order}, hidden_dim: {self.args.hidden_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "nste":
            self.logger.info(f"model: {self.args.model_name}, alpha: {self.args.nste_alpha}, beta: {self.args.nste_beta}, hidden_dim: {self.args.hidden_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "dirgnn":
            self.logger.info(f"model: {self.args.model_name}, alpha: {self.args.dirgnn_alpha}, hidden_dim: {self.args.hidden_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "dhypr":
            self.logger.info(f"model: {self.args.model_name}, proximity: {self.args.dhypr_proximity}, hidden_dim: {self.args.hidden_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "ugcl":
            self.logger.info(f"model: {self.args.model_name}, loss weight: {self.args.loss_weight}, augment ratio: {self.args.ugcl_augment}, contrastive batch: {self.args.contrastive_batch}, tau: {self.args.temp},  hidden_dim: {self.args.hidden_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "digcl":
            self.logger.info(f"model: {self.args.model_name}, contrastive batch: {self.args.contrastive_batch}, tau: {self.args.temp}, hidden_dim: {self.args.hidden_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "a2dug":
            self.logger.info(f"model: {self.args.model_name}, prop_steps: {self.args.prop_steps}, r: {self.args.r}")
        elif self.args.model_name == "lightdic":
            self.logger.info(f"model: {self.args.model_name}, q: {self.q}, prop_steps: {self.args.prop_steps}, edge_dim: {self.args.edge_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "map":
            self.logger.info(f"model: {self.args.model_name}, q: {self.q}, hidden_dim: {self.args.hidden_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "mapplus":
            self.logger.info(f"model: {self.args.model_name}, prop_steps: {self.args.prop_steps}, num_layers: {self.args.num_layers}, q: {self.q}, hidden_dim: {self.args.hidden_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "srw":
            self.logger.info(f"model: {self.args.model_name}, walk_len: {self.args.walk_len}, walk_time: {self.args.walk_time}, hidden_dim: {self.args.hidden_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "dirw":
            self.logger.info(f"model: {self.args.model_name}, walk_len: {self.args.walk_len}, walk_time: {self.args.walk_time}, cof: {self.args.walk_cof}, delta: {self.args.walk_delta}, hidden_dim: {self.args.hidden_dim}, hidden_att_dim: {self.args.hidden_att_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "lrw":
            self.logger.info(f"model: {self.args.model_name}, hidden_dim: {self.args.hidden_dim}, hidden_att_dim: {self.args.hidden_att_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "lrwv2":
            self.logger.info(f"model: {self.args.model_name}, hidden_dim: {self.args.hidden_dim}, hidden_att_dim: {self.args.hidden_att_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "ood":
            self.logger.info(f"model: {self.args.model_name}, hidden_dim: {self.args.hidden_dim}, dropout: {self.args.dropout}")
        elif self.args.model_name == "canet":
            self.logger.info(f"model: {self.args.model_name}, hidden_dim: {self.args.hidden_dim}, dropout: {self.args.dropout}")

    def model_init(self):
        if self.args.model_name == "gcn":
            model = GCN(r=self.args.r, 
                        feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim, 
                        dropout=self.args.dropout, 
                        task_level=self.task_level)
        elif self.args.model_name == "gat":
            model = GAT(r=self.args.r, num_heads=self.args.num_heads,
                        feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim, 
                        dropout=self.args.dropout, 
                        task_level=self.task_level)

        elif self.args.model_name == "sgc":
            model = SGC(prop_steps=self.args.prop_steps, r=self.args.r, 
                        feat_dim=self.feat_dim, edge_dim=self.args.edge_dim, output_dim=self.output_dim, 
                        dropout=self.args.dropout, 
                        task_level=self.task_level)

        elif self.args.model_name == "ssgc":
            model = SSGC(prop_steps=self.args.prop_steps, r=self.args.r, 
                         feat_dim=self.feat_dim, edge_dim=self.args.edge_dim, output_dim=self.output_dim,
                         dropout=self.args.dropout,
                         task_level=self.task_level)

        elif self.args.model_name == "nafs":
            model = NAFS(prop_steps=self.args.prop_steps, r=self.args.r, 
                         feat_dim=self.feat_dim, edge_dim=self.args.edge_dim, output_dim=self.output_dim,
                         dropout=self.args.dropout,
                         task_level=self.task_level)

        elif self.args.model_name == "sign":
            model = SIGN(prop_steps=self.args.prop_steps, r=self.args.r, 
                         feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim,
                         num_layers=self.args.num_layers, dropout=self.args.dropout,
                         task_level=self.task_level)

        elif self.args.model_name == "gbp":
            model = GBP(prop_steps=self.args.prop_steps, r=self.args.r, message_alpha=self.args.message_alpha,
                        feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim,
                        num_layers=self.args.num_layers, dropout=self.args.dropout,
                        task_level=self.task_level)

        elif self.args.model_name == "gamlp":
            model = GAMLP(prop_steps=self.args.prop_steps, r=self.args.r, 
                          feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim,
                          num_layers=self.args.num_layers, dropout=self.args.dropout,
                          task_level=self.task_level)

        elif self.args.model_name == "arma":
            model = ARMA(r=self.args.r, 
                         poly_order=self.args.poly_order,
                         feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim,
                         dropout=self.args.dropout,
                         task_level=self.task_level)
            
        elif self.args.model_name == "gprgnn":
            model = GPRGNN(r=self.args.r, 
                           gpr_alpha=self.args.gpr_alpha, poly_order=self.args.poly_order,
                           feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim,
                           dropout=self.args.dropout,
                           task_level=self.task_level)
            
        elif self.args.model_name == "powerconv":
            model = PolyConv(conv="power", r=self.args.r, 
                             init_poly_coeff=self.args.init_poly_coeff, poly_order=self.args.poly_order,
                             feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim,
                             dropout=self.args.dropout,
                             task_level=self.task_level)

        elif self.args.model_name == "legendconv":
            model = PolyConv(conv="legend", r=self.args.r, 
                             init_poly_coeff=self.args.init_poly_coeff, poly_order=self.args.poly_order,
                             feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim,
                             dropout=self.args.dropout,
                             task_level=self.task_level)
            
        elif self.args.model_name == "chebyconv":
            model = PolyConv(conv="cheby", r=self.args.r, 
                             init_poly_coeff=self.args.init_poly_coeff, poly_order=self.args.poly_order,
                             feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim,
                             dropout=self.args.dropout,
                             task_level=self.task_level)
            
        elif self.args.model_name == "bernnet":
            model = PolyConv(conv="bern", r=self.args.r, 
                             init_poly_coeff=self.args.init_poly_coeff, poly_order=self.args.poly_order,
                             feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim,
                             dropout=self.args.dropout,
                             task_level=self.task_level)
            
        elif self.args.model_name == "jacobiconv":
            model = PolyConv(conv="jacobi", r=self.args.r, 
                             init_poly_coeff=self.args.init_poly_coeff, poly_order=self.args.poly_order,
                             feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim,
                             dropout=self.args.dropout,
                             task_level=self.task_level)
    
        elif self.args.model_name == "magnet":
            model = MagNet(r=self.args.r, q=self.q, data_name=self.args.data_name,
                           feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim,
                           dropout=self.args.dropout,
                           task_level=self.task_level)

        elif self.args.model_name == "dgcn":
            model = DGCN(r=self.args.r, 
                         feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim,
                         dropout=self.args.dropout,
                         task_level=self.task_level)

        elif self.args.model_name == "digcn":
            model = DiGCN(r=self.args.r, ppr_alpha=self.args.ppr_alpha, 
                          feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim,
                          dropout=self.args.dropout,
                          task_level=self.task_level)

        elif self.args.model_name == "digcnappr":
            model = DiGCNAPPR(r=self.args.r, ppr_alpha=self.args.ppr_alpha, 
                              feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim,
                              dropout=self.args.dropout,
                              task_level=self.task_level)
            
        elif self.args.model_name == "digcnib":
            model = DiGCNIB(r=self.args.r, ppr_alpha=self.args.ppr_alpha, 
                            feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim, 
                            dropout=self.args.dropout, 
                            task_level=self.task_level)

        elif self.args.model_name == "dimpa":
            model = DIMPA(neighbor_hops=self.args.neighbor_hops,
                          feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim,
                          dropout=self.args.dropout,
                          task_level=self.task_level)

        elif self.args.model_name == "mgc":
            model = MGC(filter_order=self.args.filter_order, r=self.args.r, q=self.q, 
                        feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim,
                        dropout=self.args.dropout, 
                        task_level=self.task_level)
            
        elif self.args.model_name == "nste":
            model = NSTE(nste_alpha=self.args.nste_alpha, nste_beta=self.args.nste_beta,
                         feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim,
                         dropout=self.args.dropout,
                         task_level=self.task_level)

        elif self.args.model_name == "dirgnn":
            model = DirGNN(alpha=self.args.dirgnn_alpha,
                           feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim,
                           dropout=self.args.dropout,
                           task_level=self.task_level)

        elif self.args.model_name == "dhypr":
            model = D_HYPR(proximity=self.args.dhypr_proximity, in_features=self.feat_dim,
                           hidden_dim=self.args.hidden_dim, out_features=self.output_dim,
                           dropout=self.args.dropout,
                           task_level=self.task_level)
            
        elif self.args.model_name == "ugcl":
            model = UGCL(ratio=self.args.ugcl_augment, batch_size=self.args.contrastive_batch, tau=self.args.temp,
                         feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim,
                         dropout=self.args.dropout,
                         task_level=self.task_level)

        elif self.args.model_name == "digcl":
            model = DiGCL(r=self.args.r, batch_size=self.args.contrastive_batch, tau=self.args.temp,
                          feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim,
                          pro_dim=self.args.pro_dim, dropout=self.args.dropout, curr_type=self.args.curr_type, 
                          epoch=self.args.num_epochs,
                          task_level=self.task_level)
            
        elif self.args.model_name == "a2dug":
            model = A2DUG(prop_steps=self.args.prop_steps, r=self.args.r,
                          feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim,
                          dropout=self.args.dropout, num_nodes=self.num_nodes,
                          task_level=self.task_level)
            
        elif self.args.model_name == "lightdic":
            model = LightDiC(prop_steps=self.args.prop_steps, r=self.args.r, q=self.q, data_name=self.args.data_name,
                             feat_dim=self.feat_dim, edge_dim=self.args.edge_dim, output_dim=self.output_dim, 
                             dropout=self.args.dropout, 
                             task_level=self.task_level)
            
        elif self.args.model_name == "srw":
            model = RandomWalk(walk_time=self.args.walk_time, walk_len=self.args.walk_len, n=self.num_nodes, 
                               label=self.label, feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, 
                               output_dim=self.output_dim, dropout=self.args.dropout, task_level=self.task_level)
            
        elif self.args.model_name == "dirw":
            model = DiRandomWalk(data_name=self.args.data_name, n=self.num_nodes, hidden_att_dim=self.args.hidden_att_dim, 
                                 feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim, 
                                 cof=self.args.walk_cof, delta=self.args.walk_delta, walk_time=self.args.walk_time, 
                                 walk_len=self.args.walk_len, dropout=self.args.dropout, task_level=self.task_level)
        elif self.args.model_name == "lrw":
            model = LearnableRandomWalk(data_name=self.args.data_name, n=self.num_nodes, hidden_att_dim=self.args.hidden_att_dim, 
                                 feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim, 
                                 cof=self.args.walk_cof, delta=self.args.walk_delta, walk_time=self.args.walk_time, 
                                 walk_len=self.args.walk_len, dropout=self.args.dropout, task_level=self.task_level, y=self.label)
        elif self.args.model_name == "lrwv2":
            model = LearnableRandomWalkV2(data_name=self.args.data_name, n=self.num_nodes, hidden_att_dim=self.args.hidden_att_dim, 
                                 feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim, 
                                 cof=self.args.walk_cof, delta=self.args.walk_delta, walk_time=self.args.walk_time, 
                                 walk_len=self.args.walk_len, dropout=self.args.dropout, task_level=self.task_level, y=self.label)
        elif self.args.model_name == "ood":
            model = OOD(data_name=self.args.data_name, dataset=self.dataset, args=self.args,n=self.num_nodes,
                                 feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim,  
                                dropout=self.args.dropout, walk_len=self.args.walk_len, task_level=self.task_level)
            
        elif self.args.model_name == "canet":
            model = CaNet(self.args.data_name, self.dataset.x.shape[1], self.output_dim, self.args, self.device)
            
        elif self.args.model_name == "map":
            model = MAP(q=self.q, feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim, 
                        label=self.label, test_idx=self.test_idx, dropout=self.args.dropout, task_level=self.task_level)
            
        elif self.args.model_name == "mapplus":
            model = MAPplus(prop_steps=self.args.prop_steps, num_layers=self.args.num_layers, use_att=self.args.use_att,
                            q=self.q, feat_dim=self.feat_dim, hidden_dim=self.args.hidden_dim, output_dim=self.output_dim, 
                            label=self.label, test_idx=self.test_idx, dropout=self.args.dropout, task_level=self.task_level)
            
        else:
            return NotImplementedError

        return model
