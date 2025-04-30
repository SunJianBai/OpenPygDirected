import time
import torch
import numpy as np
import torch.nn as nn
from torch import Tensor
import scipy.sparse as sp
import torch.nn.functional as F
from model.utils import scipy_sparse_mat_to_torch_sparse_tensor

from .utils import ComLastMessageOp  
from .utils import SymDirMagLaplacianGraphOp 


class ComBaseSGModel(nn.Module):
    def __init__(self):
        super(ComBaseSGModel, self).__init__()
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
        # if self.pre_graph_op is not None:
        #     self.real_processed_feat_list, self.imag_processed_feat_list = \
        #     self.pre_graph_op.propagate(adj, feature)
        #     if self.pre_msg_op.aggr_type in [
        #         "proj_concat", "learnable_weighted", "iterate_learnable_weighted"]:
        #         self.pre_msg_learnable = True
        #     else:
        #         self.pre_msg_learnable = False
        #         self.real_processed_feature, self.imag_processed_feature = self.pre_msg_op.aggregate(
        #             self.real_processed_feat_list, self.imag_processed_feat_list)

        # else: 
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
            if self.post_msg_op.aggr_type in [
                "proj_concat", "learnable_weighted", "iterate_learnable_weighted"]:
                raise ValueError(
                    "Learnable weighted message operator is not supported in the post-processing phase!")
            output = F.softmax(output, dim=1)
            output = output.detach().numpy()
            output = self.post_graph_op.propagate(adj, output)
            output = self.post_msg_op.aggregate(output)

        return output

    # a wrapper of the forward function
    def model_forward(self, idx, device, ori=None):
        return self.forward(idx, device, ori)

    def forward(self, idx, device, ori=None):
        real_processed_feature = None
        imag_processed_feature = None
        if self.base_model.real_adj != None or self.base_model.imag_adj != None:
            self.base_model.real_adj = self.base_model.real_adj.to(device)
            self.base_model.imag_adj = self.base_model.imag_adj.to(device)
            real_processed_feature = self.real_processed_feature.to(device)
            imag_processed_feature = self.imag_processed_feature.to(device)
            if ori is not None: self.base_model.query_edges = ori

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
        return output[idx] if (self.base_model.query_edges is None and (self.base_model.real_adj != None or self.base_model.imag_adj != None)) else output



class ComLogisticRegression(nn.Module):
    def __init__(self, feat_dim, edge_dim, output_dim, task_level):
        super(ComLogisticRegression, self).__init__()
        self.real_adj = None
        self.imag_adj = None
        self.query_edges = None
        if task_level == "edge":
            self.real_fc = nn.Linear(feat_dim, edge_dim)
            self.imag_fc = nn.Linear(feat_dim, edge_dim)
            self.real_imag_linear = nn.Linear(edge_dim*4, output_dim)
        else:
            self.real_fc = nn.Linear(feat_dim, output_dim)
            self.imag_fc = nn.Linear(feat_dim, output_dim)
            self.one_dim_conv = nn.Linear(output_dim*2, output_dim)
        

    def forward(self, real_feature, imag_feature):
        real_feature = self.real_fc(real_feature)
        imag_feature = self.imag_fc(imag_feature)
        real_x = real_feature
        imag_x = imag_feature
        if self.query_edges == None:
            x = torch.cat((real_x, imag_x), dim=-1)
            x = self.one_dim_conv(x)
            return x
        else:
            x = torch.cat((real_x[self.query_edges[:, 0]], real_x[self.query_edges[:, 1]],
                        imag_x[self.query_edges[:, 0]], imag_x[self.query_edges[:, 1]]), dim=-1)
            x = self.real_imag_linear(x)
            return x



class S2DiConv(ComBaseSGModel):
    def __init__(self, data_name, prop_steps, r, q, feat_dim, edge_dim, output_dim, task_level):
        super(S2DiConv, self).__init__()
        
        self.pre_graph_op = SymDirMagLaplacianGraphOp("dirsgc", data_name, prop_steps, r=r, q=q)
        self.pre_msg_op = ComLastMessageOp()
        self.base_model = ComLogisticRegression(feat_dim, edge_dim, output_dim, task_level)