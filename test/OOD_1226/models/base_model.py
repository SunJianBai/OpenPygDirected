import networkx as nx
import numpy as np
import os
import scipy as sp
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
import scipy.sparse as sp

from scipy.sparse import csr_matrix, coo_matrix
from torch import Tensor

from models.utils import scipy_sparse_mat_to_torch_sparse_tensor
from operators.utils import normalize
from torch_geometric.utils import remove_self_loops
import sklearn
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import mutual_info_score
import time

class BaseSGModel(nn.Module):
    def __init__(self):
        super(BaseSGModel, self).__init__()
        self.naive_graph_op = None
        self.pre_graph_op, self.pre_msg_op = None, None
        self.post_graph_op, self.post_msg_op = None, None
        self.base_model = None
        self.processed_feat_list = None
        self.processed_feature = None
        self.pre_msg_learnable = False

    def preprocess(self, adj, feature):
        if self.pre_graph_op is not None:
            self.processed_feat_list = self.pre_graph_op.propagate(adj, feature)
            if self.pre_msg_op.aggr_type in ["proj_concat", "learnable_weighted", "iterate_learnable_weighted"]:
                self.pre_msg_learnable = True
            else:
                self.pre_msg_learnable = False
                self.processed_feature = self.pre_msg_op.aggregate(self.processed_feat_list)
        else: 
            if self.naive_graph_op is not None:
                self.base_model.adj = self.naive_graph_op.construct_adj(adj)
                if not isinstance(self.base_model.adj, sp.csr_matrix): 
                    raise TypeError("The adjacency matrix must be a scipy csr sparse matrix!")
                elif self.base_model.adj.shape[1] != feature.shape[0]: 
                    raise ValueError("Dimension mismatch detected for the adjacency and the feature matrix!")
                self.base_model.adj = scipy_sparse_mat_to_torch_sparse_tensor(self.base_model.adj)
            self.pre_msg_learnable = False
            self.processed_feature = torch.FloatTensor(feature)

    def postprocess(self, adj, output):
        if self.post_graph_op is not None:
            if self.post_msg_op.aggr_type in ["proj_concat", "learnable_weighted", "iterate_learnable_weighted"]:
                raise ValueError("Learnable weighted message operator is not supported in the post-processing phase!")
            output = self.post_graph_op.propagate(adj, output)
            output = self.post_msg_op.aggregate(output)
        return output

    def model_forward(self, idx, device, ori=None):
        return self.forward(idx, device, ori)

    def forward(self, idx, device, ori):
        processed_feature = None
        if self.base_model.adj is not None:
            self.base_model.adj = self.base_model.adj.to(device)
            processed_feature = self.processed_feature.to(device)
            if ori is not None:
                self.base_model.query_edges = ori
        else:
            if idx is None and self.processed_feature is not None: 
                idx = torch.arange(self.processed_feature.shape[0])
            if self.pre_msg_learnable is False:
                processed_feature = self.processed_feature[idx].to(device)
            else:
                transferred_feat_list = [feat[idx].to(device) for feat in self.processed_feat_list]
                processed_feature = self.pre_msg_op.aggregate(transferred_feat_list)
            
        output = self.base_model(processed_feature)
        return output[idx] if self.base_model.query_edges is None and self.base_model.adj is not None else output


class BaseAttentionModel(nn.Module):
    def __init__(self):
        super(BaseAttentionModel, self).__init__()
        self.naive_graph_op = None
        self.pre_graph_op, self.pre_msg_op = None, None
        self.post_graph_op, self.post_msg_op = None, None
        self.base_model = None
        self.processed_feat_list = None
        self.processed_feature = None
        self.pre_msg_learnable = False

    def preprocess(self, adj, feature):
        if self.pre_graph_op is not None:
            self.processed_feat_list = self.pre_graph_op.propagate(adj, feature)
            if self.pre_msg_op.aggr_type in ["proj_concat", "learnable_weighted", "iterate_learnable_weighted"]:
                self.pre_msg_learnable = True
            else:
                self.pre_msg_learnable = False
                self.processed_feature = self.pre_msg_op.aggregate(self.processed_feat_list)
        else: 
            if self.naive_graph_op is not None:
                self.base_model.adj = self.naive_graph_op.construct_adj(adj)
                self.base_model.adj = torch.tensor(self.base_model.adj, dtype=torch.int64)
            self.pre_msg_learnable = False
            self.processed_feature = torch.FloatTensor(feature)

    def postprocess(self, adj, output):
        if self.post_graph_op is not None:
            if self.post_msg_op.aggr_type in ["proj_concat", "learnable_weighted", "iterate_learnable_weighted"]:
                raise ValueError("Learnable weighted message operator is not supported in the post-processing phase!")
            output = self.post_graph_op.propagate(adj, output)
            output = self.post_msg_op.aggregate(output)
        return output

    def model_forward(self, idx, device, ori=None):
        return self.forward(idx, device, ori)

    def forward(self, idx, device, ori):
        processed_feature = None
        if self.base_model.adj is not None:
            self.base_model.adj = self.base_model.adj.to(device)
            processed_feature = self.processed_feature.to(device)
            if ori is not None:
                self.base_model.query_edges = ori
        else:
            if idx is None and self.processed_feature is not None: 
                idx = torch.arange(self.processed_feature.shape[0])
            if self.pre_msg_learnable is False:
                processed_feature = self.processed_feature[idx].to(device)
            else:
                transferred_feat_list = [feat[idx].to(device) for feat in self.processed_feat_list]
                processed_feature = self.pre_msg_op.aggregate(transferred_feat_list)
            
        output = self.base_model(processed_feature)
        return output[idx] if self.base_model.query_edges is None and self.base_model.adj is not None else output


class BasePolyModel(nn.Module):
    def __init__(self, conv):
        super(BasePolyModel, self).__init__()
        self.conv = conv
        self.naive_graph_op = None
        self.base_model = None
        self.post_graph_op, self.post_msg_op = None, None

    def preprocess(self, adj, feature):
        if self.naive_graph_op is not None:
            if self.conv == "bern":
                self.base_model.adj1, self.base_model.adj2 = self.naive_graph_op.construct_adj(adj)
                if not isinstance(self.base_model.adj1, sp.csr_matrix) or not isinstance(self.base_model.adj2, sp.csr_matrix):
                    raise TypeError("The adjacency matrix must be a scipy csr sparse matrix!")
                elif self.base_model.adj1.shape[1] != feature.shape[0] or self.base_model.adj2.shape[1] != feature.shape[0]:
                    raise ValueError("Dimension mismatch detected for the adjacency and the feature matrix!")
                self.base_model.adj1 = scipy_sparse_mat_to_torch_sparse_tensor(self.base_model.adj1)
                self.base_model.adj2 = scipy_sparse_mat_to_torch_sparse_tensor(self.base_model.adj2)

            else:
                self.base_model.adj = self.naive_graph_op.construct_adj(adj)
                if not isinstance(self.base_model.adj, sp.csr_matrix):
                    raise TypeError("The adjacency matrix must be a scipy csr sparse matrix!")
                elif self.base_model.adj.shape[1] != feature.shape[0]:
                    raise ValueError("Dimension mismatch detected for the adjacency and the feature matrix!")
                self.base_model.adj = scipy_sparse_mat_to_torch_sparse_tensor(self.base_model.adj)
                
        self.naive_graph_op.init_conv_func()
        self.pre_msg_learnable = False
        self.processed_feature = torch.FloatTensor(feature)

    def postprocess(self, adj, output):
        return output
    
    def model_forward(self, idx, device, ori=None):
        return self.forward(idx, device, ori)

    def forward(self, idx, device, ori):
        processed_feature = None
        if self.base_model.adj != None or (self.base_model.adj1 != None and self.base_model.adj2 != None):
            if self.base_model.adj != None: 
                self.base_model.adj = self.base_model.adj.to(device)
            else: 
                self.base_model.adj1, self.base_model.adj2 = self.base_model.adj1.to(device), self.base_model.adj2.to(device)

            if ori is not None: 
                self.base_model.query_edges = ori
            processed_feature = self.processed_feature.to(device)
        output = self.base_model(self.naive_graph_op.conv_fn, processed_feature)
        return output[idx] if self.base_model.query_edges is None else output


class IdentifyBaseSGModel(nn.Module):
    def __init__(self):
        super(IdentifyBaseSGModel, self).__init__()
        self.processed_feature = None
        self.naive_graph_op = None
        self.pre_graph_op, self.pre_msg_op = None, None
        self.post_graph_op, self.post_msg_op = None, None
        self.base_model = None

    def preprocess(self, adj, feature): 
        if self.naive_graph_op is not None:
            self.base_model.adj = self.naive_graph_op.construct_adj(adj)
            if not isinstance(self.base_model.adj, sp.csr_matrix):
                raise TypeError("The real/imag adjacency matrix must be a scipy csr sparse matrix!")
            elif self.base_model.adj.shape[1] != feature.shape[0]:
                raise ValueError("Dimension mismatch detected for the un/in/out adjacency and the feature matrix!")
        else:
            raise ValueError("TwoDirBaseSGModel must predefine the graph structure operator!")
        
        self.pre_msg_learnable = False
        self.processed_feature = torch.FloatTensor(feature)

    def postprocess(self, adj, output):
        return output

    def model_forward(self, idx, device, ori=None):
        return self.forward(idx, device, ori)

    def forward(self, idx, device, ori):
        processed_feature = None
        processed_feature = self.processed_feature.to(device)
        if ori is not None: self.base_model.query_edges = ori
        output = self.base_model(processed_feature, device)
        return output[idx] if self.base_model.query_edges is None else output
    

class ComplexLinearRankBaseSGModel(nn.Module):
    def __init__(self):
        super(ComplexLinearRankBaseSGModel, self).__init__()
        self.naive_graph_op = None
        self.pre_graph_op, self.pre_msg_op = None, None
        self.post_graph_op, self.post_msg_op = None, None
        self.base_model = None

        self.processed_feat_list = None
        self.processed_feature = None
        self.pre_msg_learnable = False

    def preprocess(self, adj, feature):
        if self.pre_graph_op is not None:
            self.processed_feature = self.pre_graph_op.propagate(adj, feature)

    def postprocess(self, adj, output):
        if self.post_graph_op is not None:
            output = F.softmax(output, dim=1)
            output = output.detach().numpy()
            output = self.post_graph_op.propagate(adj, output)
        return output

    def model_forward(self, idx, device, ori=None):
        return self.forward(idx, device, ori)

    def forward(self, idx, device, ori):
        if ori is not None: 
            self.base_model.query_edges = ori
        if idx is None and self.processed_feature is not None: 
            idx = torch.arange(self.processed_feature.shape[0])
        processed_feature = self.processed_feature[idx].to(device)
        output = self.base_model(processed_feature)
        return output[idx] if self.base_model.query_edges is None and (self.base_model.real_adj != None or self.base_model.imag_adj != None) else output


class ComplexBaseSGModel(nn.Module):
    def __init__(self):
        super(ComplexBaseSGModel, self).__init__()
        self.naive_graph_op = None
        self.pre_graph_op, self.pre_msg_op = None, None
        self.post_graph_op, self.post_msg_op = None, None
        self.base_model = None

        self.real_processed_feat_list = None
        self.imag_processed_feat_list = None
        self.real_processed_feature = None
        self.imag_processed_feature = None
        self.pre_msg_learnable = False

    def preprocess(self, adj, feature):
        if self.pre_graph_op is not None:
            self.real_processed_feat_list, self.imag_processed_feat_list = self.pre_graph_op.propagate(adj, feature)
            if self.pre_msg_op.aggr_type in ["proj_concat", "learnable_weighted", "iterate_learnable_weighted"]:
                self.pre_msg_learnable = True
            else:
                self.pre_msg_learnable = False
                self.real_processed_feature, self.imag_processed_feature = self.pre_msg_op.aggregate(self.real_processed_feat_list, self.imag_processed_feat_list)

        else:
            if self.naive_graph_op is not None:
                self.base_model.real_adj, self.base_model.imag_adj = self.naive_graph_op.construct_adj(adj)
                if not isinstance(self.base_model.real_adj, sp.csr_matrix) or not isinstance(self.base_model.imag_adj, sp.csr_matrix):
                    raise TypeError("The real/imag adjacency matrix must be a scipy csr sparse matrix!")
                elif self.base_model.real_adj.shape[1] != feature.shape[0] or self.base_model.imag_adj.shape[1] != feature.shape[0]:
                    raise ValueError("Dimension mismatch detected for the real/imag adjacency and the feature matrix!")
                self.base_model.real_adj = scipy_sparse_mat_to_torch_sparse_tensor(self.base_model.real_adj)
                self.base_model.imag_adj = scipy_sparse_mat_to_torch_sparse_tensor(self.base_model.imag_adj)
            self.pre_msg_learnable = False
            self.real_processed_feature = torch.FloatTensor(feature)
            self.imag_processed_feature = torch.FloatTensor(feature)

    def postprocess(self, adj, output):
        if self.post_graph_op is not None:
            if self.post_msg_op.aggr_type in ["proj_concat", "learnable_weighted", "iterate_learnable_weighted"]:
                raise ValueError("Learnable weighted message operator is not supported in the post-processing phase!")
            output = F.softmax(output, dim=1)
            output = output.detach().numpy()
            output = self.post_graph_op.propagate(adj, output)
            output = self.post_msg_op.aggregate(output)
        return output

    def model_forward(self, idx, device, ori=None):
        return self.forward(idx, device, ori)

    def forward(self, idx, device, ori):
        real_processed_feature = None
        imag_processed_feature = None
        if self.base_model.real_adj is not None or self.base_model.imag_adj is not None:
            self.base_model.real_adj = self.base_model.real_adj.to(device)
            self.base_model.imag_adj = self.base_model.imag_adj.to(device)
            real_processed_feature = self.real_processed_feature.to(device)
            imag_processed_feature = self.imag_processed_feature.to(device)
            if ori is not None:
                self.base_model.query_edges = ori
        else:
            if idx is None and self.real_processed_feature is not None: 
                idx = torch.arange(self.real_processed_feature.shape[0]) if isinstance(self.real_processed_feature, Tensor) else torch.arange(self.real_processed_feature[0].shape[0]) 
            if self.pre_msg_learnable is False:
                if isinstance(self.real_processed_feature, Tensor):
                    real_processed_feature = self.real_processed_feature[idx].to(device)
                    imag_processed_feature = self.imag_processed_feature[idx].to(device)
                else:
                    real_processed_feature = [feat[idx].to(device) for feat in self.real_processed_feature]
                    imag_processed_feature = [feat[idx].to(device) for feat in self.imag_processed_feature]
            else:
                real_transferred_feat_list = [feat[idx].to(device) for feat in self.real_processed_feature]
                imag_transferred_feat_list = [feat[idx].to(device) for feat in self.imag_processed_feature]
                real_processed_feature, imag_processed_feature = self.pre_msg_op.aggregate(
                    real_transferred_feat_list, imag_transferred_feat_list)
                
        output = self.base_model(real_processed_feature, imag_processed_feature)
        return output[idx] if self.base_model.query_edges is None and self.base_model.real_adj is not None and self.base_model.imag_adj is not None else output
    

class ProximityBaseSGModel(nn.Module):
    def __init__(self):
        super(ProximityBaseSGModel, self).__init__()
        self.naive_graph_op = None
        self.pre_graph_op, self.pre_msg_op = None, None
        self.post_graph_op, self.post_msg_op = None, None
        self.base_model = None

        self.one_processed_feat_list = None
        self.two_processed_feat_list = None
        self.one_processed_feature = None
        self.two_processed_feature = None

        self.pre_msg_learnable = False

    def preprocess(self, adj, feature):
        if self.naive_graph_op is not None:
            self.base_model.one_adj, self.base_model.two_adj = self.naive_graph_op.construct_adj(adj)
            if not isinstance(self.base_model.one_adj, sp.csr_matrix) or not isinstance(self.base_model.two_adj, sp.csr_matrix):
                raise TypeError("The real/imag adjacency matrix must be a scipy csr sparse matrix!")
            elif self.base_model.one_adj.shape[1] != feature.shape[0] or self.base_model.two_adj.shape[1] != feature.shape[0]:
                raise ValueError("Dimension mismatch detected for the un/in/out adjacency and the feature matrix!")
            self.base_model.one_adj = scipy_sparse_mat_to_torch_sparse_tensor(self.base_model.one_adj)
            self.base_model.two_adj = scipy_sparse_mat_to_torch_sparse_tensor(self.base_model.two_adj)
        else:
            raise ValueError("ProximityBaseSGModel must predefine the graph structure operator!")
        self.pre_msg_learnable = False
        self.original_feature = torch.FloatTensor(feature)
        self.one_processed_feature = torch.FloatTensor(feature)
        self.two_processed_feature = torch.FloatTensor(feature)

    def postprocess(self, adj, output):
        return output

    def model_forward(self, idx, device, ori=None):
        return self.forward(idx, device, ori)

    def forward(self, idx, device, ori):
        one_processed_feature = None
        two_processed_feature = None
        self.base_model.one_adj = self.base_model.one_adj.to(device)
        self.base_model.two_adj = self.base_model.two_adj.to(device)
        one_processed_feature = self.one_processed_feature.to(device)
        two_processed_feature = self.two_processed_feature.to(device)
        original_feature = self.original_feature.to(device)
        if ori is not None:
            self.base_model.query_edges = ori
        output = self.base_model(original_feature, one_processed_feature, two_processed_feature)
        return output[idx] if self.base_model.query_edges is None else output


class DichotomyBaseSGModel(nn.Module):
    def __init__(self):
        super(DichotomyBaseSGModel, self).__init__()
        self.naive_graph_op = None
        self.pre_graph_op, self.pre_msg_op = None, None
        self.post_graph_op, self.post_msg_op = None, None
        self.base_model = None

        self.un_processed_feat_list = None
        self.in_processed_feat_list = None
        self.out_processed_feat_list = None
        self.un_processed_feature = None
        self.in_processed_feature = None
        self.out_processed_feature = None
        self.pre_msg_learnable = False

    def preprocess(self, adj, feature): 
        if self.naive_graph_op is not None:
            self.base_model.un_adj, self.base_model.in_adj, self.base_model.out_adj = self.naive_graph_op.construct_adj(adj)
            if not isinstance(self.base_model.un_adj, sp.csr_matrix) or not isinstance(self.base_model.in_adj, sp.csr_matrix) or not isinstance(self.base_model.out_adj, sp.csr_matrix):
                raise TypeError("The real/imag adjacency matrix must be a scipy csr sparse matrix!")
            elif self.base_model.un_adj.shape[1] != feature.shape[0] or self.base_model.in_adj.shape[1] != feature.shape[0] or self.base_model.out_adj.shape[1] != feature.shape[0]:
                raise ValueError("Dimension mismatch detected for the un/in/out adjacency and the feature matrix!")
            self.base_model.un_adj = scipy_sparse_mat_to_torch_sparse_tensor(self.base_model.un_adj)
            self.base_model.in_adj = scipy_sparse_mat_to_torch_sparse_tensor(self.base_model.in_adj)
            self.base_model.out_adj = scipy_sparse_mat_to_torch_sparse_tensor(self.base_model.out_adj)
        else:
            raise ValueError("DichotomyBaseSGModel must predefine the graph structure operator!")
        
        self.pre_msg_learnable = False
        self.un_processed_feature = torch.FloatTensor(feature)
        self.in_processed_feature = torch.FloatTensor(feature)
        self.out_processed_feature = torch.FloatTensor(feature)

    def postprocess(self, adj, output):
        return output

    def model_forward(self, idx, device, ori=None):
        return self.forward(idx, device, ori)

    def forward(self, idx, device, ori):
        un_processed_feature = None
        in_processed_feature = None
        out_processed_feature = None
        self.base_model.un_adj = self.base_model.un_adj.to(device)
        self.base_model.in_adj = self.base_model.in_adj.to(device)
        self.base_model.out_adj = self.base_model.out_adj.to(device)
        un_processed_feature = self.un_processed_feature.to(device)
        in_processed_feature = self.in_processed_feature.to(device)
        out_processed_feature = self.out_processed_feature.to(device)
        if ori is not None: self.base_model.query_edges = ori
        output = self.base_model(un_processed_feature, in_processed_feature, out_processed_feature)
        return output[idx] if self.base_model.query_edges is None else output


class MixPathBaseSGModel(nn.Module):
    def __init__(self):
        super(MixPathBaseSGModel, self).__init__()
        self.pre_graph_op, self.pre_msg_op = None, None
        self.post_graph_op, self.post_msg_op = None, None
        self.base_model = None

    def preprocess(self, adj, feature): 
        if self.naive_graph_op is not None:
            self.base_model.adj, self.base_model.adj_t, source_index, target_index = self.naive_graph_op.construct_adj(adj)
            if not isinstance(self.base_model.adj, sp.csr_matrix) or not isinstance(self.base_model.adj_t, sp.csr_matrix):
                raise TypeError("The adjacency matrix must be a scipy csr sparse matrix!")
            elif self.base_model.adj.shape[1] != feature.shape[0] or self.base_model.adj_t.shape[1] != feature.shape[0]:
                raise ValueError("Dimension mismatch detected for the adjacency and the feature matrix!")
            self.base_model.adj = scipy_sparse_mat_to_torch_sparse_tensor(self.base_model.adj)
            self.base_model.adj_t = scipy_sparse_mat_to_torch_sparse_tensor(self.base_model.adj_t)
        self.pre_msg_learnable = False
        self.processed_souce_feature = torch.FloatTensor(feature[source_index])
        self.processed_target_feature = torch.FloatTensor(feature[target_index])

    def postprocess(self, adj, output):
        return output

    def model_forward(self, idx, device, ori=None):
        return self.forward(idx, device, ori)

    def forward(self, idx, device, ori):
        self.base_model.adj = self.base_model.adj.to(device)
        self.base_model.adj_t = self.base_model.adj_t.to(device)
        processed_souce_feature = self.processed_souce_feature.to(device)
        processed_target_feature = self.processed_target_feature.to(device)
        if ori is not None: self.base_model.query_edges = ori
        output = self.base_model(processed_souce_feature, processed_target_feature)
        return output[idx] if self.base_model.query_edges is None else output


class HeteBaseSGModel(nn.Module):
    def __init__(self):
        super(HeteBaseSGModel, self).__init__()
        self.naive_graph_op = None
        self.base_model = None
        self.post_graph_op = None
        self.processed_feature = None

    def preprocess(self, adj, feature):
        self.base_model.adj = self.naive_graph_op.construct_adj(adj)
        if not isinstance(self.base_model.adj, sp.csr_matrix):
            raise TypeError("The adjacency matrix must be a scipy csr sparse matrix!")
        elif self.base_model.adj.shape[1] != feature.shape[0]:
            raise ValueError("Dimension mismatch detected for the adjacency and the feature matrix!")
        self.base_model.adj = scipy_sparse_mat_to_torch_sparse_tensor(self.base_model.adj)
        self.processed_feature = torch.FloatTensor(feature)

    def model_forward(self, idx, device, ori=None):
        return self.forward(idx, device, ori)

    def forward(self, idx, device, ori):
        self.base_model.adj = self.base_model.adj.to(device)
        processed_feature = self.processed_feature.to(device)
        if ori is not None:
            self.base_model.query_edges = ori

        output = self.base_model(processed_feature)
        return output[idx] if self.base_model.query_edges is None and self.base_model.adj is not None else output


class HyperbolicBaseSGModel(nn.Module):
    def __init__(self):
        super(HyperbolicBaseSGModel, self).__init__()
        self.naive_graph_op = None
        self.base_model = None
        self.post_graph_op = None
        self.processed_feature = None

    def preprocess(self, adj, feature):
        self.base_model.adj = self.naive_graph_op.construct_adj(adj)
        if not isinstance(self.base_model.adj['a1_d_o_norm'], sp.csr_matrix):
            raise TypeError("The adjacency matrix must be a scipy csr sparse matrix!")
        elif self.base_model.adj['a1_d_o_norm'].shape[1] != feature.shape[0]:
            raise ValueError("Dimension mismatch detected for the adjacency and the feature matrix!")
        for key, value in self.base_model.adj.items():
            self.base_model.adj[key] = scipy_sparse_mat_to_torch_sparse_tensor(self.base_model.adj[key])
        self.base_model.nnodes = self.base_model.adj['a1_d_o_norm'].shape[0]
        embed_agg_adj_size = self.base_model.nnodes * self.base_model.nrepre
        self.processed_feature = torch.FloatTensor(feature)

        embed_agg_adj = np.zeros((embed_agg_adj_size, embed_agg_adj_size))
        for n in range(self.base_model.nnodes):
            block_start = n * self.base_model.nrepre
            embed_agg_adj[block_start][block_start + 1: block_start + self.base_model.nrepre] = 1

        embed_agg_adj = embed_agg_adj + sp.eye(embed_agg_adj.shape[0])
        self.base_model.embed_agg_adj = csr_matrix(embed_agg_adj)
        self.base_model.embed_agg_adj = scipy_sparse_mat_to_torch_sparse_tensor(
            normalize(self.base_model.embed_agg_adj.tocoo()))

    def model_forward(self, idx, device, ori=None):
        return self.forward(device, idx, ori)

    def forward(self, device, idx, ori):
        for key, value in self.base_model.adj.items():
            self.base_model.adj[key] = self.base_model.adj[key].to(device)
        self.base_model.embed_agg_adj = self.base_model.embed_agg_adj.to(device)
        processed_feature = self.processed_feature.to(device)
        if ori is not None:
            self.base_model.query_edges = ori

        output = self.base_model(processed_feature)
        return output[idx] if idx is not None else output


class ComplexContrastiveBaseSGModel(nn.Module):
    def __init__(self):
        super(ComplexContrastiveBaseSGModel, self).__init__()
        self.naive_graph_op = None
        self.base_model = None
        self.adj = None
        self.post_graph_op = None

        self.real_processed_feature = None
        self.imag_processed_feature = None

    def preprocess(self, adj, feature):
        self.adj = adj
        self.real_processed_feature = torch.FloatTensor(feature)
        self.imag_processed_feature = torch.FloatTensor(feature)

    def model_forward(self, idx, device, train_flag=None, ori=None):
        return self.forward(idx, device, train_flag, ori)

    def forward(self, idx, device, train_flag, ori):
        self.base_model.real_adj_1, self.base_model.imag_adj_1, self.base_model.real_adj_2, self.base_model.imag_adj_2, = \
            self.naive_graph_op.construct_adj(self.adj, train_flag)
        if not isinstance(self.base_model.real_adj_1, sp.csr_matrix): 
            raise TypeError("The adjacency matrix must be a scipy csr sparse matrix!")
        elif self.base_model.real_adj_1.shape[1] != self.real_processed_feature.shape[0]: 
            raise ValueError("Dimension mismatch detected for the adjacency and the feature matrix!")
        self.base_model.real_adj_1 = scipy_sparse_mat_to_torch_sparse_tensor(self.base_model.real_adj_1)
        self.base_model.imag_adj_1 = scipy_sparse_mat_to_torch_sparse_tensor(self.base_model.imag_adj_1)
        self.base_model.real_adj_2 = scipy_sparse_mat_to_torch_sparse_tensor(self.base_model.real_adj_2)
        self.base_model.imag_adj_2 = scipy_sparse_mat_to_torch_sparse_tensor(self.base_model.imag_adj_2)
        self.base_model.real_adj_1 = self.base_model.real_adj_1.to(device)
        self.base_model.imag_adj_1 = self.base_model.imag_adj_1.to(device)
        self.base_model.real_adj_2 = self.base_model.real_adj_2.to(device)
        self.base_model.imag_adj_2 = self.base_model.imag_adj_2.to(device)
        real_processed_feature = self.real_processed_feature.to(device)
        imag_processed_feature = self.imag_processed_feature.to(device)
        if ori is not None:
            self.base_model.query_edges = ori
        
        if train_flag is None:
            output = self.base_model(real_processed_feature, imag_processed_feature, train_flag)
            return output[idx] if self.base_model.query_edges is None else output
        else:
            output, contrastive_loss = self.base_model(real_processed_feature, imag_processed_feature, train_flag)
            output = output[idx] if self.base_model.query_edges is None else output
            return output, contrastive_loss


class PprApproxContrastiveBaseSGModel(nn.Module):
    def __init__(self):
        super(PprApproxContrastiveBaseSGModel, self).__init__()
        self.naive_graph_op = None
        self.base_model = None
        self.post_graph_op = None

        self.processed_feature = None

    def preprocess(self, adj, feature):
        self.naive_graph_op.build_adj(adj)
        self.processed_feature = torch.FloatTensor(feature)

    def model_forward(self, device, epoch):
        return self.forward(device, epoch)

    def forward(self, device, epoch):
        adj_1, adj_2 = self.naive_graph_op.construct_adj(epoch)
        if not isinstance(adj_1, sp.csr_matrix) or not isinstance(adj_2, sp.csr_matrix): 
            raise TypeError("The adjacency matrix must be a scipy csr sparse matrix!")
        elif adj_1.shape[1] != self.processed_feature.shape[0] or adj_2.shape[1] != self.processed_feature.shape[0]: 
            raise ValueError("Dimension mismatch detected for the adjacency and the feature matrix!")
        adj_1 = scipy_sparse_mat_to_torch_sparse_tensor(adj_1)
        adj_2 = scipy_sparse_mat_to_torch_sparse_tensor(adj_2)
        adj_1 = adj_1.to(device)
        adj_2 = adj_2.to(device)

        processed_feature = self.processed_feature.to(device)

        output_1 = self.base_model(processed_feature, adj_1)
        output_2 = self.base_model(processed_feature, adj_2)

        return output_1, output_2
    
    def val_forward(self, device):
        adj = self.naive_graph_op.val_adj
        adj = scipy_sparse_mat_to_torch_sparse_tensor(adj)
        adj = adj.to(device)
        processed_feature = self.processed_feature.to(device)

        return self.base_model(processed_feature, adj)
    

class A2DUGBaseModel(nn.Module):
    def __init__(self):
        super(A2DUGBaseModel, self).__init__()
        self.naive_graph_op = None
        self.pre_graph_op, self.pre_msg_op = None, None
        self.post_graph_op, self.post_msg_op = None, None
        self.base_model = None

        self.un_processed_feat_list = None
        self.a_processed_feat_list = None
        self.at_processed_feat_list = None
        self.un_processed_feature = None
        self.a_processed_feature = None
        self.at_processed_feature = None
        self.original_feature = None
        self.pre_msg_learnable = False

    def preprocess(self, adj, feature):
        if self.naive_graph_op is not None:
            self.base_model.un_norm, self.base_model.a_norm, self.base_model.at_norm = self.naive_graph_op.construct_adj(adj)
            if not isinstance(self.base_model.a_norm, sp.csr_matrix) or not isinstance(self.base_model.at_norm, sp.csr_matrix):
                raise TypeError("The real/imag adjacency matrix must be a scipy csr sparse matrix!")
            elif self.base_model.a_norm.shape[1] != feature.shape[0] or self.base_model.at_norm.shape[1] != feature.shape[0]:
                raise ValueError("Dimension mismatch detected for the un/in/out adjacency and the feature matrix!")

            self.base_model.un_norm = scipy_sparse_mat_to_torch_sparse_tensor(self.base_model.un_norm)
            self.base_model.a_norm = scipy_sparse_mat_to_torch_sparse_tensor(self.base_model.a_norm)
            self.base_model.at_norm = scipy_sparse_mat_to_torch_sparse_tensor(self.base_model.at_norm)
        self.un_processed_feat_list, self.a_processed_feat_list, self.at_processed_feat_list = \
            self.naive_graph_op.propagate(adj, feature)
        self.original_feature = torch.FloatTensor(feature)
        self.pre_msg_learnable = False
        self.un_processed_feature = torch.cat(self.un_processed_feat_list, dim=1)
        self.a_processed_feature = torch.cat(self.a_processed_feat_list, dim=1)
        self.at_processed_feature = torch.cat(self.at_processed_feat_list, dim=1)

    def postprocess(self, adj, output):
        if self.post_graph_op is not None:
            if self.post_msg_op.aggr_type in [
                "proj_concat", "learnable_weighted", "iterate_learnable_weighted"]:
                raise ValueError(
                    "Learnable weighted message operator is not supported in the post-processing phase!")
            output = F.softmax(output, dim=1)
            output = output.detach().numpy()
            output = self.post_graph_op.propagate(adj, output)
            output = self.post_msg_op.aggregate(output)

        return output
    
    def model_forward(self, idx, device, ori=None):
        return self.forward(idx, device, ori)

    def forward(self, idx, device, ori):
        self.base_model.un_norm = self.base_model.un_norm.to(device)
        self.base_model.a_norm = self.base_model.a_norm.to(device)
        self.base_model.at_norm = self.base_model.at_norm.to(device)
        original_feature = self.original_feature.to(device)
        un_processed_feature = self.un_processed_feature.to(device)
        a_processed_feature = self.a_processed_feature.to(device)
        at_processed_feature = self.at_processed_feature.to(device)
        if ori is not None: 
            self.base_model.query_edges = ori
        output = self.base_model(original_feature, un_processed_feature, a_processed_feature, at_processed_feature)
        return output[idx] if self.base_model.query_edges is None else output


class RandomWalkBaseModel(nn.Module):
    def __init__(self, n):
        super(RandomWalkBaseModel, self).__init__()
        self.n = n

        self.walk_op = None
        self.base_model = None

        self.processed_feature = None
        self.post_graph_op = None

    def preprocess(self, adj, feature):
        adj = adj.tocoo()
        edges = np.stack((adj.row, adj.col), axis=1)

        self.walk_op.graph = nx.Graph()
        self.walk_op.graph.add_nodes_from(range(self.n))
        self.walk_op.graph.add_edges_from(edges)

        self.processed_feature = torch.FloatTensor(feature)
        self.base_model.path_feature = F.embedding(torch.tensor(self.walk_op.walk()), self.processed_feature)

    def postprocess(self, adj, output):
        return output

    def model_forward(self, idx, device, ori=None):
        return self.forward(idx, device, ori)

    def forward(self, idx, device, ori):
        self.base_model.path_feature = self.base_model.path_feature.to(device)
        if ori is not None:
            self.base_model.query_edges = ori
        output = self.base_model()
        return output[idx] if self.base_model.query_edges is None else output


class DiRandomWalkBaseModel(nn.Module):
    def __init__(self, n, data_name):
        super(DiRandomWalkBaseModel, self).__init__()
        self.n = n
        self.data_name = data_name

        self.walk_op = None
        self.base_model = None

        self.post_graph_op = None

    def preprocess(self, adj, feature):
        adj = adj.tocoo()

        self.walk_op.graph = nx.DiGraph()
        nodes = range(self.n)
        self.walk_op.graph.add_nodes_from(nodes)
        edges = np.stack((adj.row, adj.col), axis=1)
        self.walk_op.graph.add_edges_from(edges)

        self.walk_op.feature = torch.FloatTensor(feature)

        self.base_model.path_feature, self.base_model.mask = self.walk_op.walk()

    def postprocess(self, adj, output):
        return output

    def model_forward(self, idx, device, ori=None):
        return self.forward(idx, device, ori)

    def forward(self, idx, device, ori):
        self.base_model.path_feature = self.base_model.path_feature.to(device)
        self.base_model.mask = self.base_model.mask.to(device)
        processed_feature = self.walk_op.feature.to(device)
        if ori is not None:
            self.base_model.query_edges = ori
        output = self.base_model(processed_feature)
        return output[idx] if self.base_model.query_edges is None else output
    
class LearnableRandomWalkBaseModel(nn.Module):
    def __init__(self, n, data_name, y):
        super(LearnableRandomWalkBaseModel, self).__init__()
        self.n = n
        self.data_name = data_name
        self.y = y
        labels = y
        n_points = 10
        labels = labels.float().reshape(self.n, 1)
        self.label_grid = torch.linspace(labels.min().item(), labels.max().item(), n_points).reshape(-1, 1)
        self.p_labels = self.entropy(labels, self.label_grid, bandwidth=1.0, n_points=n_points)
        
        self.base_model = None
        self.tau = 0.5
        self.post_graph_op = None
        self.random_walk_time=[]
        self.loss_cal_time=[]
        self.rw_grid = None
        self.label_grid = None
        self.joint_grid = None
        self.device = None
        self.device_2 = torch.device('cuda:1')
        
        self.rw_grid = None
        self.label_grid = None
        self.joint_grid = None
        
        '''
        n_points = 1000
        self.rw_grid = torch.linspace(0, 1, n_points).reshape(-1, 1)
        self.label_grid = torch.linspace(self.y.min().item(), self.y.max().item(), n_points).reshape(-1, 1)
        self.joint_grid = torch.linspace(min(0,self.y.min().item()), max(1, self.y.max().item()), n_points).reshape(-1, 1)
        self.rw_grid = self.rw_grid.to(self.device)
        self.label_grid = self.label_grid.to(self.device)
        self.joint_grid = self.joint_grid.to(self.device)
        self.rw_grid.requires_grad = False
        self.label_grid.requires_grad = False
        self.joint_grid.requires_grad = False
        '''

    def preprocess(self, adj, feature):
        start_time = time.time()
        adj = adj.tocoo()
        self.adj_a = adj
        #self.adj_aa = adj @ adj
        #self.adj_aa = self.adj_aa.tocoo()
        #row = self.adj_aa.row
        #col = self.adj_aa.col
        #mask = self.adj_aa.row != self.adj_aa.col
        #data = self.adj_aa.data
        #self.adj_aa = coo_matrix((data[mask], (row[mask], col[mask])), shape=(self.n, self.n))
        self.base_model.adj_a = self.adj_a
        #self.base_model.adj_aa = self.adj_aa
        self.base_model.graph_a = nx.Graph()
        #self.base_model.graph_aa = nx.Graph()
        nodes = range(self.n)
        self.x = torch.FloatTensor(feature)
        self.base_model.graph_a.add_nodes_from(nodes)
        edges = np.stack((self.adj_a.row, self.adj_a.col), axis=1)
        self.base_model.graph_a.add_edges_from(edges)
        
        #self.base_model.graph_aa.add_nodes_from(nodes)
        #edges = np.stack((self.adj_aa.row, self.adj_aa.col), axis=1)
        #self.base_model.graph_aa.add_edges_from(edges)
        end_time = time.time()
        #print(f"The time of preprocessing is: {end_time-start_time}")

        #self.walk_op.feature = torch.FloatTensor(feature)

        #self.base_model.path_feature, self.base_model.mask = self.walk_op.walk()

    def postprocess(self, adj, output):
        return output

    def model_forward(self, device, idx, ori=None):
        return self.forward(device, idx, ori)

    def forward(self, device, idx, ori):
        self.x = self.x.to(device)
        #self.x.requires_grad=True
        if ori is not None:
            self.base_model.query_edges = ori
        #print(device)
        walks, rw = self.base_model(self.x, device, idx)
        return walks, rw
    
    def kde(self, x, x_grid, bandwidth=1.0, n_points=1000):
        """
        Kernel Density Estimation (KDE) for continuous data using Gaussian kernels.

        Args:
        - x: tensor of data points (batch size, 1)
        - bandwidth: bandwidth for the kernel
        - n_points: number of points for evaluation of density

        Returns:
        - density: estimated density for each point in x
        """
        #print(x)
        n = x.size(0)*x.size(1)
        #x_grid = torch.linspace(x.min().item(), x.max().item(), n_points).reshape(-1, 1)
        #x_grid = x_grid.to(self.device)
        #x_grid.requires_grad=False
        diff = x.reshape(n, 1) - x_grid.reshape(1, n_points)
        kernel = torch.exp(-0.5 * (diff / bandwidth) ** 2)
        density = kernel.sum(dim=0) / (n * bandwidth * torch.sqrt(torch.tensor(2 * torch.pi)))
        return density
        
    def entropy(self, x, x_grid, bandwidth=1.0, n_points=1000):
        """
        Compute the entropy of a distribution using Kernel Density Estimation (KDE).
    
        Args:
        - x: tensor of data points (batch size, 1)
        - bandwidth: bandwidth for the kernel
        - n_points: number of points for evaluation of density
    
        Returns:
        - entropy: estimated entropy of the distribution
        """
        density = self.kde(x, x_grid, bandwidth, n_points)
        density_log = torch.log(density + 1e-10)  # Add small value to avoid log(0)
        entropy = -torch.sum(density * density_log) * (x.max() - x.min()) / n_points
        return entropy
    def loss(self, walks, rw, device):
        start_time = time.time()
        rw = rw.cpu()
        rw.requires_grad=True
        labels = self.y
        #labels = labels.to(device)
        #labels.requires_grad=False
        self.device = device
        #print(labels)
        #rw = rw.reshape((self.n)
        #print(f"The labels of random walks are: {labels[walks.int()]}")
        
        #效率太低
        '''
        y_ = torch.zeros(max(labels)+1, dtype=torch.float)
        for i in range(max(labels)+1):
            y_[i] = (torch.sum(labels==i))
        y_ = F.softmax(y_ / self.tau)
        H_rw, H_y, H_rw_y = 0.0, 0.0, 0.0

        for i in range(self.n):
            if rw[i]!=0:
                H_rw -= rw[i]*torch.log(rw[i])
        for i in range(max(labels)+1):
            if y_[i]!=0:
                H_y -= (y_[i])*torch.log(y_[i])
        for i in range(self.n):
            if rw[i]*y_[labels[i]]!=0:
                H_rw_y -= rw[i]*y_[labels[i]]*torch.log(rw[i]*y_[labels[i]])
        #print(H_rw)
        #print(H_y)
        #print(H_rw_y)
        #H_rw, H_y = max(H_rw, 1e-5), max(H_y, 1e-5)
        return -(H_rw + H_y-H_rw_y)
        '''
        
        #无法计算梯度
        '''
        bins = labels.max().item()+1
        labels = labels.float()
        rw_bin = torch.histc(rw, bins=bins, min=rw.min().item(), max=rw.max().item())
        labels = torch.histc(labels, bins=bins, min=labels.min().item(), max=labels.max().item())
        rw_bin.requires_grad = True
        labels.requires_grad = False
        print(rw_bin, labels)
        joint_hist = torch.histc(
        torch.stack([rw_bin, labels], dim=-1).view(-1,2),
        bins=bins*bins
        )
        joint_prob = joint_hist / joint_hist.sum()
        rw_prob = rw_bin / rw_bin.sum()
        labels_prob = labels / labels.sum()
        #print(joint_prob)
        for i in range(bins):
            for j in range(bins):
                p_rw_y = joint_prob[i*bins+j]
                p_rw = max(rw_prob[i],0.001)
                p_y = max(labels_prob[j],0.001)
                if p_rw_y>0.001:
                    mi += p_rw_y*torch.log(p_rw_y/(p_rw*p_y))
        '''
        
        #chatgpt给的代码有问题，没有梯度，需要进一步研究kde-based MI
        #print(self.n)
        
        labels = labels.float().reshape(self.n, 1)   
        rw = rw.reshape(self.n, 1)     
        joint = torch.cat([rw,labels], dim=1)
        
        n_points = 10
        
        self.rw_grid = torch.linspace(rw.min().item(), rw.max().item(), n_points).reshape(-1, 1)
        #self.label_grid = torch.linspace(labels.min().item(), labels.max().item(), n_points).reshape(-1, 1)
        self.joint_grid = torch.linspace(joint.min().item(), joint.max().item(), n_points).reshape(-1, 1)
        
        p_rw = self.entropy(rw, self.rw_grid, bandwidth=1.0, n_points=n_points)
        #p_labels = self.entropy(labels, self.label_grid, bandwidth=1.0, n_points=n_points)
        p_joint = self.entropy(joint, self.joint_grid, bandwidth=1.0, n_points=n_points)
        #print(self.p_labels)
        mi=(p_rw + self.p_labels - p_joint)
        end_time = time.time()
        self.loss_cal_time.append(end_time-start_time)
        self.random_walk_time.append(self.base_model.cal_time)
        
        #del self.rw_grid
        #del self.label_grid
        #del self.joint_grid
        #print(torch.cuda.memory_stats())
        #print(f"The time of loss calculation is: {end_time-start_time}")
        return -mi
        
        #print(rw_prob)
        #print(labels_prob)
        
        
        #无法计算梯度
        '''
        mi = mutual_info_classif(rw, labels)
        loss = -mi
        #print(loss)
        return loss
        '''
        
        
        '''
        rw = rw.cpu().detach().numpy()
        mi_scores = mutual_info_score(rw, labels)
        mi_scores = torch.Tensor(mi_scores)
        return mi_scores
        '''
        
class LearnableRandomWalkBaseModelV2(nn.Module):
    def __init__(self, n, data_name, y):
        super(LearnableRandomWalkBaseModelV2, self).__init__()
        self.n = n
        self.data_name = data_name
        self.y = y
        labels = y
        n_points = 10
        labels = labels.float().reshape(self.n, 1)
        #self.label_grid = torch.linspace(labels.min().item(), labels.max().item(), n_points).reshape(-1, 1)
        #self.p_labels = self.entropy(labels, self.label_grid, bandwidth=1.0, n_points=n_points)
        
        self.base_model = None
        self.tau = 0.5
        self.post_graph_op = None
        self.random_walk_time=[]
        self.loss_cal_time=[]
        self.rw_grid = None
        self.label_grid = None
        self.joint_grid = None
        self.device = None
        self.device_2 = torch.device('cuda:1')
        
        self.rw_grid = None
        self.label_grid = None
        self.joint_grid = None
        
        '''
        n_points = 1000
        self.rw_grid = torch.linspace(0, 1, n_points).reshape(-1, 1)
        self.label_grid = torch.linspace(self.y.min().item(), self.y.max().item(), n_points).reshape(-1, 1)
        self.joint_grid = torch.linspace(min(0,self.y.min().item()), max(1, self.y.max().item()), n_points).reshape(-1, 1)
        self.rw_grid = self.rw_grid.to(self.device)
        self.label_grid = self.label_grid.to(self.device)
        self.joint_grid = self.joint_grid.to(self.device)
        self.rw_grid.requires_grad = False
        self.label_grid.requires_grad = False
        self.joint_grid.requires_grad = False
        '''
    def kde(self, x, x_grid, bandwidth=1.0, n_points=1000):
        """
        Kernel Density Estimation (KDE) for continuous data using Gaussian kernels.

        Args:
        - x: tensor of data points (batch size, 1)
        - bandwidth: bandwidth for the kernel
        - n_points: number of points for evaluation of density

        Returns:
        - density: estimated density for each point in x
        """
        n = x.size(0)*x.size(1)
        diff = x.reshape(n, 1) - x_grid.reshape(1, n_points)
        kernel = torch.exp(-0.5 * (diff / bandwidth) ** 2)
        density = kernel.sum(dim=0) / (n * bandwidth * torch.sqrt(torch.tensor(2 * torch.pi)))
        return density
        
    def entropy(self, x, x_grid, bandwidth=1.0, n_points=1000):
        """
        Compute the entropy of a distribution using Kernel Density Estimation (KDE).
    
        Args:
        - x: tensor of data points (batch size, 1)
        - bandwidth: bandwidth for the kernel
        - n_points: number of points for evaluation of density
    
        Returns:
        - entropy: estimated entropy of the distribution
        """
        density = self.kde(x, x_grid, bandwidth, n_points)
        density_log = torch.log(density + 1e-10)  # Add small value to avoid log(0)
        entropy = -torch.sum(density * density_log) * (x.max() - x.min()) / n_points
        return entropy
    def preprocess(self, adj, feature):
        start_time = time.time()
        adj = adj.tocoo()
        self.adj_a = adj
        #self.adj_aa = adj @ adj
        #self.adj_aa = self.adj_aa.tocoo()
        #row = self.adj_aa.row
        #col = self.adj_aa.col
        #mask = self.adj_aa.row != self.adj_aa.col
        #data = self.adj_aa.data
        #self.adj_aa = coo_matrix((data[mask], (row[mask], col[mask])), shape=(self.n, self.n))
        self.base_model.adj_a = self.adj_a
        #self.base_model.adj_aa = self.adj_aa
        self.base_model.graph_a = nx.Graph()
        self.base_model.y=self.y
        #self.base_model.label_grid = self.label_grid
        #self.base_model.p_labels = self.p_labels
        #self.base_model.graph_aa = nx.Graph()
        nodes = range(self.n)
        self.x = torch.FloatTensor(feature)
        self.base_model.graph_a.add_nodes_from(nodes)
        edges = np.stack((self.adj_a.row, self.adj_a.col), axis=1)
        self.base_model.graph_a.add_edges_from(edges)
        
        #self.base_model.graph_aa.add_nodes_from(nodes)
        #edges = np.stack((self.adj_aa.row, self.adj_aa.col), axis=1)
        #self.base_model.graph_aa.add_edges_from(edges)
        end_time = time.time()
        #print(f"The time of preprocessing is: {end_time-start_time}")

        #self.walk_op.feature = torch.FloatTensor(feature)

        #self.base_model.path_feature, self.base_model.mask = self.walk_op.walk()

    def postprocess(self, adj, output):
        return output

    def model_forward(self, device, train_idx, walk_time, ori=None):
        return self.forward(device, train_idx, walk_time, ori)

    def forward(self, device, train_idx, walk_time, ori):
        self.x = self.x.to(device)
        #self.x.requires_grad=True
        if ori is not None:
            self.base_model.query_edges = ori
        #print(device)
        losses = self.base_model(self.x, device, train_idx, walk_time)
        return losses
    
class OODBaseModel(nn.Module):
    def __init__(self, n, data_name, walk_len):
        super(OODBaseModel, self).__init__()
        self.n = n
        self.data_name = data_name
        self.base_model = None
        self.post_graph_op = None
        self.x = None
        self.walk_op = None
        self.walk_len = walk_len
        self.multineighbors = torch.zeros(self.n, self.walk_len+1)
        self.cof = 0.75
        self.weights = (self.cof ** np.arange(self.walk_len+1, dtype=np.float32))
        self.weights /= self.weights.sum()

    def preprocess(self, adj, feature):
        '''
        adj = adj.tocoo()
        self.adj_a = adj
        self.adj_aa = adj @ adj
        self.adj_aa = self.adj_aa.tocoo()
        row = self.adj_aa.row
        col = self.adj_aa.col
        mask = self.adj_aa.row != self.adj_aa.col
        data = self.adj_aa.data
        self.adj_aa = coo_matrix((data[mask], (row[mask], col[mask])), shape=(self.n, self.n))
        self.base_model.adj_a = self.adj_a
        self.base_model.adj_aa = self.adj_aa
        self.base_model.graph_a = nx.Graph()
        self.base_model.graph_aa = nx.Graph()
        nodes = range(self.n)
        self.x = feature
        self.base_model.graph_a.add_nodes_from(nodes)
        edges = np.stack((self.adj_a.row, self.adj_a.col), axis=1)
        self.base_model.graph_a.add_edges_from(edges)

        self.base_model.graph_aa.add_nodes_from(nodes)
        edges = np.stack((self.adj_aa.row, self.adj_aa.col), axis=1)
        self.base_model.graph_aa.add_edges_from(edges)
        '''
        device = torch.device(0)
        self.x = feature
        for i in range(self.n):
            walk, rw = self.walk_op.model_forward(device, i, 1)
            while walk.shape[0]<self.walk_len+1:
                walk = torch.cat((walk, torch.tensor(i).reshape(1)))
            #print(walk)
            for j in range(self.walk_len+1):
                self.multineighbors[i,j] = walk[j].int()

        row = np.arange(self.n)
        data = np.ones(self.n)
        for i in range(self.walk_len+1):
            col = self.multineighbors[:,i].numpy()
            geom = coo_matrix((data, (row, col)), shape=(self.n, self.n))
            feature = geom @ feature
            self.x = torch.cat((self.x, torch.tensor((feature)*self.weights[i])), dim=1)

        self.x = self.x.float()
        self.x = torch.FloatTensor(self.x)
        #self.walk_op.feature = torch.FloatTensor(feature)

        #self.base_model.path_feature, self.base_model.mask = self.walk_op.walk()

    def postprocess(self, adj, output):
        return output

    def model_forward(self, device, idx, ori=None):
        return self.forward(device, idx, ori)

    def forward(self, device, idx, ori):
        self.x = self.x.to(device)
        if ori is not None:
            self.base_model.query_edges = ori
        #print(device)
        output= self.base_model(self.x, device)
        #print(output)
        return output[idx]
    