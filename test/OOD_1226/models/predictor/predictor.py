import numpy as np
import torch,torch_geometric
import torch.nn as nn
import torch.nn.functional as F

from scipy.sparse import csr_matrix
from torch_geometric.utils import add_self_loops, degree
from torch_geometric.nn import GATConv

from models.complex_act import DHYPRLayer, PoincareBall, HypAgg, A2DUG_MLP
from models.utils import scipy_sparse_mat_to_torch_sparse_tensor, zeros, glorot, squeeze_first_dimension, two_dim_weighted_add
from torch_sparse import SparseTensor, matmul

import time
import psutil
import os
#from models.undirected.lrw import LearnableRandomWalk

class LogisticRegression(nn.Module):
    def __init__(self, feat_dim, edge_dim, output_dim, dropout, task_level):
        super(LogisticRegression, self).__init__()
        self.adj = None
        self.query_edges = None
        self.dropout = nn.Dropout(dropout)
        if task_level == "edge": 
            self.fc_node_edge = nn.Linear(feat_dim, edge_dim) 
            self.linear = nn.Linear(2*edge_dim, output_dim)
        else:
            self.fc_node_edge = nn.Linear(feat_dim, output_dim)

    def forward(self, feature):
        feature = squeeze_first_dimension(feature)
        
        if self.query_edges is None:
            output = self.fc_node_edge(feature)
        else:
            x = self.fc_node_edge(feature)
            x = torch.cat((x[self.query_edges[:, 0]], x[self.query_edges[:, 1]]), dim=-1)
            x = self.dropout(x)
            output = self.linear(x)
        return output


class MultiLayerPerceptron(nn.Module):
    def __init__(self, feat_dim, hidden_dim, num_layers, output_dim, dropout, task_level="node"):
        super(MultiLayerPerceptron, self).__init__()
        self.adj = None
        self.query_edges = None
        if num_layers < 2:
            raise ValueError("MLP must have at least two layers!")
        self.num_layers = num_layers
        self.fcs_node_edge = nn.ModuleList()
        self.fcs_node_edge.append(nn.Linear(feat_dim, hidden_dim))
        for _ in range(num_layers - 2):
            self.fcs_node_edge.append(nn.Linear(hidden_dim, hidden_dim))
        
        if task_level == "node":
            self.fcs_node_edge.append(nn.Linear(hidden_dim, output_dim))
        else:
            self.fcs_node_edge.append(nn.Linear(hidden_dim * 2, output_dim))

        self.dropout = nn.Dropout(dropout)
        self.prelu = nn.PReLU()
        self.reset_parameters()

    def reset_parameters(self):
        gain = nn.init.calculate_gain("relu")
        for fc in self.fcs_node_edge:
            nn.init.xavier_uniform_(fc.weight, gain=gain)
            nn.init.zeros_(fc.bias)

    def forward(self, feature):
        for i in range(self.num_layers - 1):
            feature = self.fcs_node_edge[i](feature)
            feature = self.prelu(feature)
            feature = self.dropout(feature)
        if self.query_edges is None:
            output = self.fcs_node_edge[-1](feature)
        else:
            x = torch.cat((feature[self.query_edges[:, 0]], feature[self.query_edges[:, 1]]), dim=-1)
            x = self.dropout(x)
            output = self.fcs_node_edge[-1](x)
        return output


class ResMultiLayerPerceptron(nn.Module):
    def __init__(self, feat_dim, hidden_dim, num_layers, output_dim, dropout=0.8, bn=False, ln=False, task_level="node"):
        super(ResMultiLayerPerceptron, self).__init__()
        self.adj = None
        self.query_edges = None
        if num_layers < 2:
            raise ValueError("ResMLP must have at least two layers!")
        self.num_layers = num_layers
        self.fcs_node_edge = nn.ModuleList()
        self.fcs_node_edge.append(nn.Linear(feat_dim, hidden_dim))
        for _ in range(num_layers - 2):
            self.fcs_node_edge.append(nn.Linear(hidden_dim, hidden_dim))
        
        if task_level == "node":
            self.fcs_node_edge.append(nn.Linear(hidden_dim, output_dim))
        else:
            self.fcs_node_edge.append(nn.Linear(hidden_dim * 2, output_dim))

        self.bn = bn
        self.ln = ln
        if self.bn is True or self.ln is True:
            self.norms = nn.ModuleList()
            for _ in range(num_layers - 1):
                if self.bn is True: 
                    self.norms.append(nn.BatchNorm1d(hidden_dim))
                if self.ln is True: 
                    self.norms.append(nn.LayerNorm(hidden_dim))

        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, feature):
        feature = self.dropout(feature)
        feature = self.fcs_node_edge[0](feature)
        if self.bn is True:
            feature = self.norms[0](feature)
        feature = self.relu(feature)
        residual = feature

        for i in range(1, self.num_layers - 1):
            feature = self.dropout(feature)
            feature = self.fcs_node_edge[i](feature)
            if self.bn is True:
                feature = self.norms[i](feature)
            feature_ = self.relu(feature)
            feature = feature_ + residual
            residual = feature_
        feature = self.dropout(feature)
        if self.query_edges is None:
            output = self.fcs_node_edge[-1](feature)
        else:
            x = torch.cat((feature[self.query_edges[:, 0]], feature[self.query_edges[:, 1]]), dim=-1)
            output = self.fcs_node_edge[-1](x)
        return output


class GraphConvolution(nn.Module):
    def __init__(self, feat_dim, hidden_dim, output_dim, dropout, task_level):
        super(GraphConvolution, self).__init__()
        self.adj = None
        self.query_edges = None
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc1_node_edge = nn.Linear(feat_dim, hidden_dim)
        if task_level == "node":
            self.fc2_node_edge = nn.Linear(hidden_dim, output_dim)
        else:
            self.fc2_node_edge = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, feature):
        x = self.fc1_node_edge(feature)
        x = torch.mm(self.adj, x)
        x = self.relu(x)
        x = self.dropout(x)

        x = torch.mm(self.adj, x) 

        if self.query_edges is None:
            output = self.fc2_node_edge(x)
        else:
            x = torch.cat((x[self.query_edges[:, 0]], x[self.query_edges[:, 1]]), dim=-1)
            output = self.fc2_node_edge(x)
        return output


class GraphAttention(nn.Module):
    def __init__(self, feat_dim, hidden_dim, num_heads, output_dim, dropout, task_level):
        super(GraphAttention, self).__init__()
        self.adj = None
        self.query_edges = None

        self.gat1 = GATConv(feat_dim, hidden_dim, num_heads, dropout=dropout)
        self.gat2 = GATConv(hidden_dim*num_heads, int(output_dim), 1, dropout=dropout)
        self.relu = nn.ReLU()
        if task_level != "node":
            self.fc2_node_edge = nn.Linear(output_dim * 2, output_dim)

    def forward(self, feature):
        x = self.gat1(feature, self.adj)
        x = self.relu(x)
        if self.query_edges is None:
            output = self.gat2(x, self.adj)
        else:
            x = self.gat2(x, self.adj)
            x = torch.cat((x[self.query_edges[:, 0]], x[self.query_edges[:, 1]]), dim=-1)
            output = self.fc2_node_edge(x)
        return output


class PolyConvolution(nn.Module):
    def __init__(self, conv, init_poly_coeff, poly_order, feat_dim, hidden_dim, output_dim, dropout, task_level):
        super(PolyConvolution, self).__init__()
        self.adj = None
        self.adj1 = None
        self.adj2 = None
        self.query_edges = None
        self.conv = conv
        self.poly_order = poly_order
        self.init_poly_coeff = init_poly_coeff
        self.poly_coeff = nn.ParameterList([nn.Parameter(torch.tensor(float(min(1 / self.init_poly_coeff, 1))),requires_grad=True) for i in range(self.poly_order + 1)])
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc1_node_edge = nn.Linear(feat_dim, hidden_dim)
        self.fc2_node_edge = nn.Linear(hidden_dim, output_dim)
        if task_level == "edge":
            self.linear = nn.Linear(2*output_dim, output_dim)
        self.learnable_weight =  nn.Linear(output_dim + (poly_order + 1) * output_dim, 1)

    def forward(self, conv_fn, feature):
        x = self.dropout(feature)
        x = self.fc1_node_edge(x)
        x = self.relu(x)
        x = self.fc2_node_edge(x)
        x = self.dropout(x)
        poly_coeff = [self.init_poly_coeff * torch.tanh(_) for _ in self.poly_coeff]

        if self.conv != "bern":
            xs = [conv_fn(0, [x], self.adj, poly_coeff)]
            for L in range(1, self.poly_order + 1):
                tx = conv_fn(L, xs, self.adj, poly_coeff)
                xs.append(tx)
            reference_feat = torch.hstack(xs).repeat(len(xs), 1)
            adopted_feat_list = torch.hstack((reference_feat, torch.vstack(xs[0:len(xs)])))
            weight_list = F.softmax(torch.sigmoid(self.learnable_weight(adopted_feat_list).view(-1, len(xs))), dim=1)
            x = two_dim_weighted_add(xs[0:len(xs)], weight_list=weight_list)
        
        else:
            x = conv_fn(self.poly_order, x, self.adj1, self.adj2, poly_coeff)
        
        if  self.query_edges is None:
            output = x
        else:
            x = torch.cat((x[self.query_edges[:, 0]], x[self.query_edges[:, 1]]), dim=-1)
            output = self.linear(x)  
        
        return output
 

class GeneralizedPageRank(nn.Module):
    def __init__(self, gpr_alpha, poly_order, feat_dim, hidden_dim, output_dim, dropout, task_level):
        super(GeneralizedPageRank, self).__init__()
        self.adj = None
        self.query_edges = None
        self.gpr_alpha = gpr_alpha
        self.poly_order = poly_order
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc1_node_edge = nn.Linear(feat_dim, hidden_dim)
        self.fc2_node_edge = nn.Linear(hidden_dim, output_dim)
        if task_level == "edge":
            self.linear = nn.Linear(2*output_dim, output_dim)
        self.message_ppr = self.gpr_alpha*(1-self.gpr_alpha)**np.arange(self.poly_order+1)
        self.message_ppr[-1] = (1-self.gpr_alpha)**self.poly_order
        self.message_weight = nn.Parameter(torch.tensor(self.message_ppr))
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.zeros_(self.message_weight)
        for k in range(self.poly_order+1):
            self.message_weight.data[k] = self.gpr_alpha*(1-self.gpr_alpha)**k
        self.message_weight.data[-1] = (1-self.gpr_alpha)**self.poly_order

    def forward(self, feature):
        x = self.dropout(feature)
        x = self.fc1_node_edge(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2_node_edge(x)
        x = self.dropout(x)

        hidden = x*(self.message_weight[0])
        for k in range(self.poly_order):
            x = self.adj @ x
            gamma = self.message_weight[k+1]
            hidden = hidden + gamma*x

        if self.query_edges == None:
            output = hidden
        else:
            x = torch.cat((hidden[self.query_edges[:, 0]], hidden[self.query_edges[:, 1]]), dim=-1)
            output = self.linear(x)  
        
        return output


class ARMAGraphConv(nn.Module):
    def __init__(self, poly_order, feat_dim, hidden_dim, output_dim, dropout, task_level):
        super(ARMAGraphConv, self).__init__()
        self.adj = None
        self.query_edges = None
        self.poly_order = poly_order
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        if task_level == "edge":
            self.linear = nn.Linear(2*output_dim, output_dim)

        self.fc1_node_edge_init = nn.ModuleDict({str(k): nn.Linear(feat_dim, hidden_dim, bias=False) for k in range(self.poly_order)})
        self.fc1_node_edge_deep_v = nn.ModuleDict({str(k): nn.Linear(feat_dim, hidden_dim, bias=False) for k in range(self.poly_order)})
        self.bias1 = nn.Parameter(torch.Tensor(self.poly_order, 1, 1, hidden_dim))

        self.fc2_node_edge_init = nn.ModuleDict({str(k): nn.Linear(hidden_dim, output_dim, bias=False) for k in range(self.poly_order)})
        self.fc2_node_edge_deep_v = nn.ModuleDict({str(k): nn.Linear(hidden_dim, output_dim, bias=False) for k in range(self.poly_order)})
        self.bias2 = nn.Parameter(torch.Tensor(self.poly_order, 1, 1, output_dim))

        self.reset_parameters()

    def reset_parameters(self):
        for k in range(self.poly_order):
            glorot(self.fc1_node_edge_init[str(k)].weight)
            glorot(self.fc1_node_edge_deep_v[str(k)].weight)
            glorot(self.fc2_node_edge_init[str(k)].weight)
            glorot(self.fc2_node_edge_deep_v[str(k)].weight)
        zeros(self.bias1)
        zeros(self.bias2)

    def forward(self, feature):
        init_x = feature
        output = None
        for k in range(self.poly_order):
            x = torch.mm(self.adj, feature)
            x = self.fc1_node_edge_init[str(k)](x)
            x = x + self.dropout(self.fc1_node_edge_deep_v[str(k)](init_x))
            x = x + self.fc1_node_edge_deep_v[str(k)](self.dropout(init_x))
            x = x + self.bias1[k][0]
            x = self.relu(x)
            if output is None:
                output = x
            else:
                output = output + x
        output = output / self.poly_order 

        output = self.dropout(output)

        feature = output
        init_x = feature
        output = None
        for k in range(self.poly_order):
            x = torch.mm(self.adj, feature)
            x = self.fc2_node_edge_init[str(k)](x)
            x = x + self.dropout(self.fc2_node_edge_deep_v[str(k)](init_x))
            x = x + self.fc2_node_edge_deep_v[str(k)](self.dropout(init_x))
            x = x + self.bias2[k][0]
            x = self.relu(x)
            if output is None:
                output = x
            else:
                output = output + x
        output = output / self.poly_order 

        if  self.query_edges is None:
            output = output
        else:
            x = torch.cat((output[self.query_edges[:, 0]], output[self.query_edges[:, 1]]), dim=-1)
            output = self.linear(x)  
        return output
    

class Dichotomy2LayerGraphConvolution(nn.Module):
    def __init__(self, feat_dim, hidden_dim, output_dim, dropout, task_level):
        super(Dichotomy2LayerGraphConvolution, self).__init__()
        self.un_adj = None
        self.in_adj = None
        self.out_adj = None
        self.query_edges = None

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        self.lin = nn.Linear(feat_dim, hidden_dim)
        
        if task_level == "node":
            self.one_dim_conv = nn.Linear(3*hidden_dim, output_dim)
        else:
            self.linear = nn.Linear(hidden_dim*6, output_dim)

    def forward(self, un_feature, in_feature, out_feature):
        x_un = self.lin(un_feature)
        x_in = self.lin(in_feature)
        x_out = self.lin(out_feature)

        x_un = torch.mm(self.un_adj, x_un)
        x_in = torch.mm(self.in_adj, x_in)
        x_out = torch.mm(self.out_adj, x_out)
        x = torch.cat((x_un, x_in, x_out), axis=-1)

        x = self.relu(x)
        x = self.dropout(x)

        if self.query_edges is None:
            x = self.one_dim_conv(x)
        else:
            x = torch.cat((x[self.query_edges[:, 0]], x[self.query_edges[:, 1]]), dim=-1)
            x = self.linear(x)
        return x


class FastPprApprox2LayerGraphConvolution(nn.Module):
    def __init__(self, feat_dim, hidden_dim, output_dim, dropout, task_level):
        super(FastPprApprox2LayerGraphConvolution, self).__init__()
        self.adj = None
        self.query_edges = None

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        self.lin1 = nn.Linear(feat_dim, hidden_dim)
        if task_level == "node":
            self.lin2_node = nn.Linear(hidden_dim, output_dim)
        else:
            self.linear = nn.Linear(hidden_dim*2, output_dim)

    def forward(self, feature):
        x = self.lin1(feature)
        x = torch.mm(self.adj, x)
        x = self.relu(x)
        x = self.dropout(x)
        x = torch.mm(self.adj, x)

        if self.query_edges is None:
            x = self.lin2_node(x)
        else:
            x = torch.cat((x[self.query_edges[:, 0]], x[self.query_edges[:, 1]]), dim=-1)
            x = self.linear(x)
        return x


class ProximityPprApprox2LayerGraphConvolution(nn.Module):
    def __init__(self, feat_dim, hidden_dim, output_dim, dropout, task_level):
        super(ProximityPprApprox2LayerGraphConvolution, self).__init__()
        self.one_adj = None
        self.two_adj = None
        self.query_edges = None

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        self.lin1 = nn.Linear(feat_dim, hidden_dim)
        self.lin1_1 = nn.Linear(feat_dim, hidden_dim)
        self.lin1_2 = nn.Linear(feat_dim, hidden_dim)

        if task_level == "node":
            self.lin3_node = nn.Linear(hidden_dim, output_dim)
            self.lin3_1_node = nn.Linear(hidden_dim, output_dim)
            self.lin3_2_node = nn.Linear(hidden_dim, output_dim)
        else:
            self.lin3_edge = nn.Linear(hidden_dim * 2, output_dim)
            self.lin3_1_edge = nn.Linear(hidden_dim * 2, output_dim)
            self.lin3_2_edge = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, original_feature, one_processed_feature, two_processed_feature):
        x_0 = self.lin1(original_feature)
        x_1 = self.lin1_1(one_processed_feature)
        x_1 = torch.mm(self.one_adj, x_1)
        x_2 = self.lin1_2(two_processed_feature)
        x_2 = torch.mm(self.two_adj, x_2)
        x_0, x_1, x_2 = self.relu(x_0), self.relu(x_1), self.relu(x_2)
        x_0, x_1, x_2 = self.dropout(x_0), self.dropout(x_1), self.dropout(x_2)
        x = x_0 + x_1 + x_2

        if self.query_edges is None:
            x_0 = self.lin3_node(x)
            x_1 = self.lin3_1_node(x)
            x_1 = torch.mm(self.one_adj, x_1)
            x_2 = self.lin3_2_node(x)
            x_2 = torch.mm(self.two_adj, x_2)
            x = x_0 + x_1 + x_2
        else:
            x_1 = torch.mm(self.one_adj, x)
            x_2 = torch.mm(self.two_adj, x)
            x = torch.cat((x[self.query_edges[:, 0]], x[self.query_edges[:, 1]]), dim=-1)
            x_1 = torch.cat((x_1[self.query_edges[:, 0]], x_1[self.query_edges[:, 1]]), dim=-1)
            x_2 = torch.cat((x_2[self.query_edges[:, 0]], x_2[self.query_edges[:, 1]]), dim=-1)
            x_0 = self.lin3_edge(x)
            x_1 = self.lin3_1_edge(x_1)
            x_2 = self.lin3_2_edge(x_2)
            x = x_0 + x_1 + x_2
        return x


class NeuralSourceTargetEncoding(nn.Module):
    def __init__(self, alpha, beta, feat_dim, hidden_dim, output_dim, dropout, task_level):
        super(NeuralSourceTargetEncoding, self).__init__()
        self.adj = None
        self.query_edges = None
        self.alpha = alpha
        self.beta = beta
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.source_conv1 = nn.Linear(feat_dim, hidden_dim)
        self.source_conv2 = nn.Linear(hidden_dim, output_dim)
        self.targe_conv1 = nn.Linear(feat_dim, hidden_dim)
        self.targe_conv2 = nn.Linear(hidden_dim, output_dim)
        if task_level == "node":
            self.node_linear = nn.Linear(output_dim*2, output_dim)
        else:
            self.edge_linear = nn.Linear(output_dim*4, output_dim)

    def forward(self, feature, device):
        source_x = self.source_conv1(feature)
        adj = self.adj.tocoo()
        fill_value = 1
        edge_weight = torch.ones((len(adj.data), ))
        edge_index = torch.vstack((torch.LongTensor(adj.row), torch.LongTensor(adj.col)))
        edge_index, edge_weight = add_self_loops(edge_index, edge_weight, fill_value, adj.shape[0])
        row, col = edge_index
        in_degree  = degree(col)
        out_degree = degree(row)
        in_norm_inv  = pow(in_degree,  -self.alpha)
        out_norm_inv = pow(out_degree, -self.beta)
        in_norm  = in_norm_inv[col]
        out_norm = out_norm_inv[row]
        norm     = in_norm * out_norm
        adj = csr_matrix((norm, (row, col)),shape=(adj.shape[0], adj.shape[0]))
        adj = scipy_sparse_mat_to_torch_sparse_tensor(adj)
        adj = adj.to(device)
        source_x = torch.mm(adj, source_x)
        source_x = self.relu(source_x)

        source_x = self.source_conv2(source_x)
        adj = self.adj.tocoo()
        fill_value = 1
        edge_weight = torch.ones((len(adj.data), ))
        edge_index = torch.vstack((torch.LongTensor(adj.row), torch.LongTensor(adj.col)))
        edge_index, edge_weight = add_self_loops(edge_index, edge_weight, fill_value, adj.shape[0])
        edge_index = torch.flip(edge_index, [0])
        row, col = edge_index
        in_degree  = degree(col)
        out_degree = degree(row)
        in_norm_inv  = pow(in_degree,  -self.alpha)
        out_norm_inv = pow(out_degree, -self.beta)
        in_norm  = in_norm_inv[col]
        out_norm = out_norm_inv[row]
        norm     = in_norm * out_norm
        adj = csr_matrix((norm, (row, col)),shape=(adj.shape[0], adj.shape[0]))
        adj = scipy_sparse_mat_to_torch_sparse_tensor(adj)
        adj = adj.to(device)
        source_x = torch.mm(adj, source_x)

        target_x = self.targe_conv1(feature)
        adj = self.adj.tocoo()
        fill_value = 1
        edge_weight = torch.ones((len(adj.data), ))
        edge_index = torch.vstack((torch.LongTensor(adj.row), torch.LongTensor(adj.col)))
        edge_index, edge_weight = add_self_loops(
            edge_index, edge_weight, fill_value, adj.shape[0])
        edge_index = torch.flip(edge_index, [0])
        row, col = edge_index
        in_degree  = degree(col)
        out_degree = degree(row)
        in_norm_inv  = pow(in_degree,  -self.alpha)
        out_norm_inv = pow(out_degree, -self.beta)
        in_norm  = in_norm_inv[col]
        out_norm = out_norm_inv[row]
        norm     = in_norm * out_norm
        adj = csr_matrix((norm, (row, col)),shape=(adj.shape[0], adj.shape[0]))
        adj = scipy_sparse_mat_to_torch_sparse_tensor(adj)
        adj = adj.to(device)
        target_x = torch.mm(adj, target_x)
        target_x = self.relu(target_x)

        target_x = self.targe_conv2(target_x)
        adj = self.adj.tocoo()
        fill_value = 1
        edge_weight = torch.ones((len(adj.data), ))
        edge_index = torch.vstack((torch.LongTensor(adj.row), torch.LongTensor(adj.col)))
        edge_index, edge_weight = add_self_loops(edge_index, edge_weight, fill_value, adj.shape[0])
        row, col = edge_index
        in_degree  = degree(col)
        out_degree = degree(row)
        in_norm_inv  = pow(in_degree,  -self.alpha)
        out_norm_inv = pow(out_degree, -self.beta)
        in_norm  = in_norm_inv[col]
        out_norm = out_norm_inv[row]
        norm     = in_norm * out_norm
        adj = csr_matrix((norm, (row, col)),shape=(adj.shape[0], adj.shape[0]))
        adj = scipy_sparse_mat_to_torch_sparse_tensor(adj)
        adj = adj.to(device)
        target_x = torch.mm(adj, target_x)

        if self.query_edges is None:
            x = torch.cat((source_x, target_x), dim=-1)
            x = self.node_linear(x)
            return x
        else:
            x = torch.cat((source_x[self.query_edges[:, 0]], source_x[self.query_edges[:, 1]], target_x[self.query_edges[:, 0]], target_x[self.query_edges[:, 1]]), dim=-1)
            x = self.edge_linear(x)
            return x


class MixPathGraphConvolution(nn.Module):
    def __init__(self, neighbor_hops, feat_dim, hidden_dim, output_dim, dropout, task_level):
        super(MixPathGraphConvolution, self).__init__()
        self.query_edges = None
        self.neighbor_hops = neighbor_hops
        self.lin_source = nn.Linear(feat_dim, hidden_dim)
        self.lin_target = nn.Linear(feat_dim, hidden_dim)
        self.w_s = nn.Parameter(torch.FloatTensor(self.neighbor_hops + 1, 1))
        self.w_t = nn.Parameter(torch.FloatTensor(self.neighbor_hops + 1, 1))
        self.w_s.data.fill_(1.0)
        self.w_t.data.fill_(1.0)
        if task_level == "node":
            self.node_linear = nn.Linear(hidden_dim*2, output_dim)
        else:
            self.edge_linear = nn.Linear(hidden_dim*4, output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, feature_source, feature_target):
        x_souce = self.lin_source(feature_source)
        x_target = self.lin_target(feature_target)
        feat_s = self.w_s[0]*x_souce
        feat_t = self.w_t[0]*x_target
        curr_s = x_souce.clone()
        curr_t = x_target.clone()
        for h in range(1, 1+self.neighbor_hops):
            curr_s = torch.mm(self.adj, curr_s)
            curr_t = torch.mm(self.adj_t, curr_t)
            feat_s += self.w_s[h]*curr_s
            feat_t += self.w_t[h]*curr_t
        feat = torch.cat([feat_s, feat_t], dim=1)

        if self.query_edges is None:
            feat = self.dropout(feat)
            x = self.node_linear(feat)
            return x
        else:
            x = torch.cat((feat[self.query_edges[:, 0]], feat[self.query_edges[:, 1]]), dim=-1)
            x = self.dropout(x)
            x = self.edge_linear(x)
            return x


class HeteGraphConvolution(nn.Module):
    def __init__(self, feat_dim, hidden_dim, output_dim, dropout, alpha, task_level):
        super(HeteGraphConvolution, self).__init__()
        self.adj = None
        self.query_edges = None

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.alpha = alpha

        self.lin1_src_to_dst = nn.Linear(feat_dim, hidden_dim)
        self.lin1_dst_to_src = nn.Linear(feat_dim, hidden_dim)
        self.lin2_src_to_dst = nn.Linear(hidden_dim, hidden_dim)
        self.lin2_dst_to_src = nn.Linear(hidden_dim, hidden_dim)

        if task_level == "node":
            self.lin3_src_to_dst = nn.Linear(hidden_dim, output_dim)
            self.lin3_dst_to_src = nn.Linear(hidden_dim, output_dim)
        else:
            self.lin3_src_to_dst = nn.Linear(hidden_dim * 2, output_dim)
            self.lin3_dst_to_src = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, feature):
        x = self.alpha * self.lin1_src_to_dst(torch.mm(self.adj, feature)) + \
            (1 - self.alpha) * self.lin1_dst_to_src(torch.mm(self.adj.transpose(0,1), feature))
        x = self.relu(x)
        x = self.dropout(x)
        x = self.alpha * self.lin2_src_to_dst(torch.mm(self.adj, x)) + \
            (1 - self.alpha) * self.lin2_dst_to_src(torch.mm(self.adj.transpose(0,1), x))
        x = self.relu(x)
        x = self.dropout(x)

        if self.query_edges is None:
            x = self.alpha * self.lin3_src_to_dst(torch.mm(self.adj, x)) + \
                (1 - self.alpha) * self.lin3_dst_to_src(torch.mm(self.adj.transpose(0,1), x))
        else:
            x1 = torch.mm(self.adj, x)
            x1 = torch.cat((x1[self.query_edges[:, 0]], x1[self.query_edges[:, 1]]), dim=-1)
            x2 = torch.mm(self.adj.transpose(0,1), x)
            x2 = torch.cat((x2[self.query_edges[:, 0]], x2[self.query_edges[:, 1]]), dim=-1)
            x = self.alpha * self.lin3_src_to_dst(x1) + (1 - self.alpha) * self.lin3_dst_to_src(x2)

        return x


class HyperbolicGraphConvolution(nn.Module):
    def __init__(self, feat_dim, hidden_dim, output_dim, proximity, dropout, task_level):
        super(HyperbolicGraphConvolution, self).__init__()
        self.adj = None
        self.query_edges = None
        self.embed_agg_adj = None
        self.nnodes = None

        self.manifold = PoincareBall()
        self.c = nn.Parameter(torch.Tensor([1.]))
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.proximity = proximity
        self.dims = [feat_dim, hidden_dim, hidden_dim]

        if task_level == "node":
            self.node_cls = nn.Linear(hidden_dim, output_dim)
        else:
            self.edge_cls = nn.Linear(hidden_dim * 2, output_dim)

        self.curvatures = [nn.Parameter(torch.Tensor([1.])) for _ in range(2)]
        self.curvatures.append(self.c)
        self.nrepre = proximity * 4 + 1

        if proximity == 1:
            self.model1_d_i = DHYPRLayer(self.manifold, self.dims, self.curvatures, dropout)
            self.model1_d_o = DHYPRLayer(self.manifold, self.dims, self.curvatures, dropout)
            self.model1_n_i = DHYPRLayer(self.manifold, self.dims, self.curvatures, dropout)
            self.model1_n_o = DHYPRLayer(self.manifold, self.dims, self.curvatures, dropout)
        elif proximity == 2:
            self.model1_d_i = DHYPRLayer(self.manifold, self.dims, self.curvatures, dropout)
            self.model1_d_o = DHYPRLayer(self.manifold, self.dims, self.curvatures, dropout)
            self.model1_n_i = DHYPRLayer(self.manifold, self.dims, self.curvatures, dropout)
            self.model1_n_o = DHYPRLayer(self.manifold, self.dims, self.curvatures, dropout)
            self.model2_d_i = DHYPRLayer(self.manifold, self.dims, self.curvatures, dropout)
            self.model2_d_o = DHYPRLayer(self.manifold, self.dims, self.curvatures, dropout)
            self.model2_n_i = DHYPRLayer(self.manifold, self.dims, self.curvatures, dropout)
            self.model2_n_o = DHYPRLayer(self.manifold, self.dims, self.curvatures, dropout)
        elif proximity == 3:
            self.model1_d_i = DHYPRLayer(self.manifold, self.dims, self.curvatures, dropout)
            self.model1_d_o = DHYPRLayer(self.manifold, self.dims, self.curvatures, dropout)
            self.model1_n_i = DHYPRLayer(self.manifold, self.dims, self.curvatures, dropout)
            self.model1_n_o = DHYPRLayer(self.manifold, self.dims, self.curvatures, dropout)
            self.model2_d_i = DHYPRLayer(self.manifold, self.dims, self.curvatures, dropout)
            self.model2_d_o = DHYPRLayer(self.manifold, self.dims, self.curvatures, dropout)
            self.model2_n_i = DHYPRLayer(self.manifold, self.dims, self.curvatures, dropout)
            self.model2_n_o = DHYPRLayer(self.manifold, self.dims, self.curvatures, dropout)
            self.model3_d_i = DHYPRLayer(self.manifold, self.dims, self.curvatures, dropout)
            self.model3_d_o = DHYPRLayer(self.manifold, self.dims, self.curvatures, dropout)
            self.model3_n_i = DHYPRLayer(self.manifold, self.dims, self.curvatures, dropout)
            self.model3_n_o = DHYPRLayer(self.manifold, self.dims, self.curvatures, dropout)

        self.embed_agg = HypAgg(self.manifold, self.c)

    def forward(self, x):
        if self.proximity == 1:
            x1_d_is = self.model1_d_i.encode(x, self.adj['a1_d_i_norm'])
            x1_d_os = self.model1_d_o.encode(x, self.adj['a1_d_o_norm'])
            x1_n_is = self.model1_n_i.encode(x, self.adj['a1_c_i_norm'])
            x1_n_os = self.model1_n_o.encode(x, self.adj['a1_c_o_norm'])

            x1_d_i = x1_d_is[-1]
            x1_d_o = x1_d_os[-1]
            x1_n_i = x1_n_is[-1]
            x1_n_o = x1_n_os[-1]

            # target embedding
            target_context = torch.stack((x1_d_i, x1_d_o, x1_n_i, x1_n_o))
            x1_d_i_w = self.manifold.mobius_mulscaler(1.0 / 8, x1_d_i, self.c)
            x1_d_o_w = self.manifold.mobius_mulscaler(1.0 / 8, x1_d_o, self.c)
            x1_n_i_w = self.manifold.mobius_mulscaler(1.0 / 8, x1_n_i, self.c)
            x1_n_o_w = self.manifold.mobius_mulscaler(1.0 / 8, x1_n_o, self.c)

            target = self.manifold.mobius_add(
                self.manifold.mobius_add(
                    self.manifold.mobius_add(x1_d_i_w, x1_d_o_w, self.c),
                    x1_n_i_w, self.c),
                x1_n_o_w, self.c)

            target_context_feat = torch.cat((target_context, target.unsqueeze(0)), dim=0).permute(1, 0, 2)
            target_context_feat = target_context_feat.reshape(self.nnodes * self.nrepre, self.dims[-1])

            output = self.embed_agg.forward(target_context_feat, self.embed_agg_adj).reshape(
                self.nnodes, self.nrepre, self.dims[-1])[:, 0, :]

        elif self.proximity == 2:
            x1_d_is = self.model1_d_i.encode(x, self.adj['a1_d_i_norm'])
            x1_d_os = self.model1_d_o.encode(x, self.adj['a1_d_o_norm'])
            x1_n_is = self.model1_n_i.encode(x, self.adj['a1_c_i_norm'])
            x1_n_os = self.model1_n_o.encode(x, self.adj['a1_c_o_norm'])
            x2_d_is = self.model2_d_i.encode(x, self.adj['a2_d_i_norm'])
            x2_d_os = self.model2_d_o.encode(x, self.adj['a2_d_o_norm'])
            x2_n_is = self.model2_n_i.encode(x, self.adj['a2_c_i_norm'])
            x2_n_os = self.model2_n_o.encode(x, self.adj['a2_c_o_norm'])

            x1_d_i = x1_d_is[-1]
            x1_d_o = x1_d_os[-1]
            x1_n_i = x1_n_is[-1]
            x1_n_o = x1_n_os[-1]
            x2_d_i = x2_d_is[-1]
            x2_d_o = x2_d_os[-1]
            x2_n_i = x2_n_is[-1]
            x2_n_o = x2_n_os[-1]

            # target embedding
            target_context = torch.stack((x1_d_i, x1_d_o, x1_n_i, x1_n_o, x2_d_i, x2_d_o, x2_n_i, x2_n_o))
            x1_d_i_w = self.manifold.mobius_mulscaler(1.0 / 8, x1_d_i, self.c)
            x1_d_o_w = self.manifold.mobius_mulscaler(1.0 / 8, x1_d_o, self.c)
            x1_n_i_w = self.manifold.mobius_mulscaler(1.0 / 8, x1_n_i, self.c)
            x1_n_o_w = self.manifold.mobius_mulscaler(1.0 / 8, x1_n_o, self.c)
            x2_d_i_w = self.manifold.mobius_mulscaler(1.0 / 8, x2_d_i, self.c)
            x2_d_o_w = self.manifold.mobius_mulscaler(1.0 / 8, x2_d_o, self.c)
            x2_n_i_w = self.manifold.mobius_mulscaler(1.0 / 8, x2_n_i, self.c)
            x2_n_o_w = self.manifold.mobius_mulscaler(1.0 / 8, x2_n_o, self.c)

            target = self.manifold.mobius_add(
                self.manifold.mobius_add(
                    self.manifold.mobius_add(
                        self.manifold.mobius_add(
                            self.manifold.mobius_add(
                                self.manifold.mobius_add(
                                    self.manifold.mobius_add(x1_d_i_w, x1_d_o_w, self.c),
                                    x1_n_i_w, self.c),
                                x1_n_o_w, self.c),
                            x2_d_i_w, self.c),
                        x2_d_o_w, self.c),
                    x2_n_i_w, self.c),
                x2_n_o_w, self.c)

            target_context_feat = torch.cat((target_context, target.unsqueeze(0)), dim=0).permute(1, 0, 2)
            target_context_feat = target_context_feat.reshape(self.embed_agg_adj.shape[0], self.dims[-1])

            output = self.embed_agg.forward(target_context_feat, self.embed_agg_adj).reshape(
                self.nnodes, self.nrepre, self.dims[-1])[:, 0, :]

        elif self.proximity == 3:
            x1_d_is = self.model1_d_i.encode(x, self.adj['a1_d_i_norm'])
            x1_d_os = self.model1_d_o.encode(x, self.adj['a1_d_o_norm'])
            x1_n_is = self.model1_n_i.encode(x, self.adj['a1_c_i_norm'])
            x1_n_os = self.model1_n_o.encode(x, self.adj['a1_c_o_norm'])
            x2_d_is = self.model2_d_i.encode(x, self.adj['a2_d_i_norm'])
            x2_d_os = self.model2_d_o.encode(x, self.adj['a2_d_o_norm'])
            x2_n_is = self.model2_n_i.encode(x, self.adj['a2_c_i_norm'])
            x2_n_os = self.model2_n_o.encode(x, self.adj['a2_c_o_norm'])
            x3_d_is = self.model3_d_i.encode(x, self.adj['a3_d_i_norm'])
            x3_d_os = self.model3_d_o.encode(x, self.adj['a3_d_o_norm'])
            x3_n_is = self.model3_n_i.encode(x, self.adj['a3_c_i_norm'])
            x3_n_os = self.model3_n_o.encode(x, self.adj['a3_c_o_norm'])

            x1_d_i = x1_d_is[-1]
            x1_d_o = x1_d_os[-1]
            x1_n_i = x1_n_is[-1]
            x1_n_o = x1_n_os[-1]
            x2_d_i = x2_d_is[-1]
            x2_d_o = x2_d_os[-1]
            x2_n_i = x2_n_is[-1]
            x2_n_o = x2_n_os[-1]
            x3_d_i = x3_d_is[-1]
            x3_d_o = x3_d_os[-1]
            x3_n_i = x3_n_is[-1]
            x3_n_o = x3_n_os[-1]

            # target embedding
            target_context = torch.stack((x1_d_i, x1_d_o, x1_n_i, x1_n_o,
                                          x2_d_i, x2_d_o, x2_n_i, x2_n_o,
                                          x3_d_i, x3_d_o, x3_n_i, x3_n_o))
            x1_d_i_w = self.manifold.mobius_mulscaler(1.0 / 8, x1_d_i, self.c)
            x1_d_o_w = self.manifold.mobius_mulscaler(1.0 / 8, x1_d_o, self.c)
            x1_n_i_w = self.manifold.mobius_mulscaler(1.0 / 8, x1_n_i, self.c)
            x1_n_o_w = self.manifold.mobius_mulscaler(1.0 / 8, x1_n_o, self.c)
            x2_d_i_w = self.manifold.mobius_mulscaler(1.0 / 8, x2_d_i, self.c)
            x2_d_o_w = self.manifold.mobius_mulscaler(1.0 / 8, x2_d_o, self.c)
            x2_n_i_w = self.manifold.mobius_mulscaler(1.0 / 8, x2_n_i, self.c)
            x2_n_o_w = self.manifold.mobius_mulscaler(1.0 / 8, x2_n_o, self.c)
            x3_d_i_w = self.manifold.mobius_mulscaler(1.0 / 8, x3_d_i, self.c)
            x3_d_o_w = self.manifold.mobius_mulscaler(1.0 / 8, x3_d_o, self.c)
            x3_n_i_w = self.manifold.mobius_mulscaler(1.0 / 8, x3_n_i, self.c)
            x3_n_o_w = self.manifold.mobius_mulscaler(1.0 / 8, x3_n_o, self.c)

            target = self.manifold.mobius_add(
                self.manifold.mobius_add(
                    self.manifold.mobius_add(
                        self.manifold.mobius_add(
                            self.manifold.mobius_add(
                                self.manifold.mobius_add(
                                    self.manifold.mobius_add(
                                        self.manifold.mobius_add(
                                            self.manifold.mobius_add(
                                                self.manifold.mobius_add(
                                                    self.manifold.mobius_add(x1_d_i_w, x1_d_o_w, self.c),
                                                    x1_n_i_w, self.c),
                                                x1_n_o_w, self.c),
                                            x2_d_i_w, self.c),
                                        x2_d_o_w, self.c),
                                    x2_n_i_w, self.c),
                                x2_n_o_w, self.c),
                            x3_d_i_w, self.c),
                        x3_d_o_w, self.c),
                    x3_n_i_w, self.c),
                x3_n_o_w, self.c)

            target_context_feat = torch.cat((target_context, target.unsqueeze(0)), dim=0).permute(1, 0, 2)
            target_context_feat = target_context_feat.reshape(self.nnodes * self.nrepre, self.dims[-1])

            output = self.embed_agg.forward(target_context_feat, self.embed_agg_adj).reshape(
                self.nnodes, self.nrepre, self.dims[-1])[:, 0, :]

        h = self.manifold.proj_tan0(self.manifold.logmap0(output, c=self.c), c=self.c)

        if self.query_edges is None:
            h = self.node_cls(h)
            h = self.dropout(h)
        else:
            h = torch.cat((h[self.query_edges[:, 0]], h[self.query_edges[:, 1]]), dim=-1)
            h = self.edge_cls(h)
            h = self.dropout(h)

        return h


class A2DUGGraphConvolution(nn.Module):
    def __init__(self, feat_dim, hidden_dim, output_dim, num_nodes, prop_steps, dropout, task_level):
        super(A2DUGGraphConvolution, self).__init__()
        self.un_norm = None
        self.a_norm = None
        self.at_norm = None
        self.query_edges = None
        self.k = prop_steps
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_nodes = num_nodes
        self.relu = nn.ReLU()
        self.dropput = nn.Dropout(dropout)

        self.mlp_agg_un = A2DUG_MLP(self.feat_dim*self.k*2, self.hidden_dim, self.hidden_dim, self.k, dropout=0)
        self.mlp_agg_a = A2DUG_MLP(self.feat_dim*self.k*2, self.hidden_dim, self.hidden_dim, self.k, dropout=0)
        self.mlp_agg_at = A2DUG_MLP(self.feat_dim*self.k*2, self.hidden_dim, self.hidden_dim, self.k, dropout=0)

        self.mlp_x = A2DUG_MLP(self.feat_dim, self.hidden_dim, self.hidden_dim, self.k, dropout=0)
        self.mlp_un = A2DUG_MLP(self.num_nodes, self.hidden_dim, self.hidden_dim, self.k, dropout=0)
        self.mlp_a = A2DUG_MLP(self.num_nodes, self.hidden_dim, self.hidden_dim, self.k, dropout=0)
        self.mlp_at = A2DUG_MLP(self.num_nodes, self.hidden_dim, self.hidden_dim, self.k, dropout=0)

        if task_level == "node":
            self.mlp_final = A2DUG_MLP(self.hidden_dim*7, self.hidden_dim, self.output_dim, self.k, dropout=dropout)
        else:
            self.mlp_final = A2DUG_MLP(self.hidden_dim*14, self.hidden_dim, self.output_dim, self.k, dropout=dropout)

    def reset_params(self):
        self.mlp_agg_un.reset_parameters()
        self.mlp_agg_a.reset_parameters()
        self.mlp_agg_at.reset_parameters()
        self.mlp_x.reset_parameters()
        self.mlp_un.reset_parameters()
        self.mlp_a.reset_parameters()
        self.mlp_at.reset_parameters()

    def forward(self, original_feature, un_processed_feature, a_processed_feature, at_processed_feature):
        x_x = self.mlp_x(original_feature)
        x_un = self.mlp_un(self.un_norm)
        x_a = self.mlp_a(self.a_norm)
        x_at = self.mlp_at(self.at_norm)
        x_agg_un = self.mlp_agg_un(un_processed_feature)
        x_agg_a = self.mlp_agg_a(a_processed_feature)
        x_agg_at = self.mlp_agg_at(at_processed_feature)
        out = torch.cat([x_x, x_un, x_a, x_at, x_agg_un, x_agg_a, x_agg_at], dim=1)
        out = nn.functional.relu(out)
        
        if self.query_edges is not None:
            output = torch.cat((out[self.query_edges[:, 0]], out[self.query_edges[:, 1]]), dim=-1)
            out = self.mlp_final(output, self.query_edges)
        else:
            out = self.mlp_final(out)

        return out
    

class PathLinear(nn.Module):
    def __init__(self, n, walk_time, feat_dim, hidden_dim, output_dim, dropout, task_level): 
        super(PathLinear, self).__init__()
        self.n = n
        self.walk_time = walk_time

        self.adj = None
        self.query_edges = None

        self.path_feature = None

        self.relu = nn.ReLU()
        self.leakyrelu = nn.LeakyReLU()
        self.dropout = nn.Dropout(dropout)
 
        self.linear = nn.Linear(feat_dim, hidden_dim)
        self.att = nn.Linear(hidden_dim, 1)

        if task_level == "node":
            self.classification = nn.Linear(hidden_dim, output_dim)
        else:
            self.classification = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self):
        path_feature = self.relu(self.linear(self.path_feature))
        path_feature = path_feature.mean(1)
        
        node_feature = path_feature.view(self.n, self.walk_time, -1)
        node_feature = node_feature.mean(1)
        # att_weight = self.att(node_feature)
        # weight_list = F.softmax(self.leakyrelu(att_weight), dim=1)
        # node_feature = node_feature.permute(0, 2, 1)
        # node_feature = torch.bmm(node_feature, weight_list).squeeze(dim=2)

        if self.query_edges is None:
            output = self.classification(node_feature)
        else:
            output = torch.cat((node_feature[self.query_edges[:, 0]], node_feature[self.query_edges[:, 1]]), dim=-1)
            output = self.classification(output)

        return output


class DiPathLinear(nn.Module):
    def __init__(self, n, feat_dim, hidden_dim, hidden_att_dim, output_dim, dropout, task_level): 
        super(DiPathLinear, self).__init__()
        self.n = n

        self.adj = None
        self.query_edges = None

        self.path_feature = None
        self.mask = None

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
 
        self.att1 = nn.Linear(feat_dim, hidden_att_dim)
        self.att2 = nn.Linear(hidden_att_dim, 1)
        self.lrelu = nn.LeakyReLU()

        self.linear = nn.Linear(feat_dim, hidden_dim)

        if task_level == "node":
            self.classification = nn.Linear(hidden_dim, output_dim)
        else:
            self.classification = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, feature):
        att_weights = self.att2(self.lrelu(self.att1(self.path_feature)))
        att_weights = att_weights.squeeze(-1)
        att_weights.masked_fill_(~self.mask.bool(), float('-inf'))
        att_weights = F.softmax(att_weights, dim=1)
        weighted_feature = self.path_feature * att_weights.unsqueeze(-1)
        agg_feature = weighted_feature.sum(1)
        
        node_feature = self.linear(agg_feature)
        node_feature = self.relu(node_feature)
        node_feature = self.dropout(node_feature)

        if self.query_edges is None:
            output = self.classification(node_feature)
        else:
            output = torch.cat((node_feature[self.query_edges[:, 0]], node_feature[self.query_edges[:, 1]]), dim=-1)
            output = self.classification(output)

        return output

class OODModel(nn.Module):
    def __init__(self, dataset_name, n, feat_dim, hidden_dim, output_dim, dropout, walk_len, task_level): 
        super(OODModel, self).__init__()
        self.n = n
        self.walk_len = walk_len
        self.adj = None
        self.query_edges = None
        self.dataset_name = dataset_name
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.gnn2 = LRW_MLP(feat_dim*(self.walk_len+2), hidden_dim, hidden_dim, 4, dropout)
        #self.gnn3 = LRW_MLP(hidden)
        '''
        self.model_load_path = "./model_files/lrw/"+self.dataset_name+"/lrw.pth"
        self.walk_op = torch.load(self.model_load_path)
        self.walk_op.eval()
        '''
        '''
        self.message_attr = torch.nn.ParameterList()
        for _ in range(self.walk_len+1):
            self.message_attr.append(nn.Parameter(torch.FloatTensor(1), requires_grad=True))
        for index in range(self.walk_len+1):
            self.message_attr[index].data.fill_(1.0)
        '''
        #self.message_attr2 = nn.Linear(hidden_dim, hidden_dim)

        #self.lrelu = nn.LeakyReLU()

        if task_level == "node":
            self.classification = nn.Linear(hidden_dim, output_dim)
        else:
            self.classification = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, feature, device):
        embedding = self.gnn2(feature)
        embedding = self.dropout(self.relu(embedding))
        '''
        for id in range(self.n):
            walk, rw = self.walk_op.model_forward(device, id)
            #print(walk[0])
            walk = walk.clone().int()
            
            tmp = embedding[id].clone()
            #walk = walk[0].int()
            while walk.shape[0]<self.walk_len+1:
                walk = torch.cat((walk, torch.tensor(-1).clone().reshape(1)))
            for index, neighbor in enumerate(walk):
                #print(self.message_attr[index])
                if neighbor != -1:
                    tmp = tmp + self.message_attr[index]*embedding[neighbor].clone()
                else:
                    tmp = tmp + self.message_attr[index]*embedding[id].clone()
            embedding[id]=tmp
            '''
            
        #print(torch.isnan(embedding).any())
        output = self.classification(embedding)
        #print(output)
        #print(torch.isnan(output).any())
        return output

class LearnableRandomWalkModel(nn.Module):
    def __init__(self, n, feat_dim, hidden_dim, hidden_att_dim, output_dim, dropout, task_level, walk_len, tau): 
        super(LearnableRandomWalkModel, self).__init__()
        self.n = n
        self.graph_a = None
        self.graph_aa = None
        self.adj_a = None
        self.adj_aa = None
        self.query_edges = None
        self.tau = tau
        self.path_feature = None
        self.mask = None
        self.walk_len = walk_len
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.hidden_dim = hidden_dim
        self.rw = None
        self.gnn1 = LRW_MLP(feat_dim, hidden_dim, hidden_dim, 2, dropout)
        self.gnn2 = nn.Linear(self.hidden_dim, 1)
        self.cal_time=None
        
        '''
        self.layer1 = nn.Linear(feat_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.output = nn.Linear(self.hidden_dim, 1)
        '''

    def forward(self, feature, device, idx):
        start_time = time.time()
        embedding = self.gnn1(feature)
        #cosine_similarity_matrix = F.cosine_similarity(embedding.cpu().unsqueeze(1), embedding.cpu().unsqueeze(0), dim=2).to(device)
        #embedding = self.layer1(feature)

        #embedding = self.layer2(embedding)
        #embedding = self.relu(embedding)
        #embedding = self.dropout(embedding)
        #tmp = embedding @ embedding.T
        #P_nodes2nodes = embedding @ embedding.T
        #print(P_nodes2nodes[2566, 2565])
        #nodes = np.arange(0, self.n)
        #start = np.random.choice(nodes)
        #start = torch.randint(0, self.n,(1,1)).reshape(1)
        start = torch.tensor(idx, dtype=torch.int).reshape(1).to(device)
        walks = torch.Tensor().to(device)
        walks = torch.cat((walks, start))
        start_time_2 = time.time()
        enu_neigh_time =0
        random_gen = 0
        for _ in range(self.walk_len):
            start_time_4 = time.time()
            node = walks[-1]
            #print(node)
            neighbors = torch.tensor(list(self.graph_a.neighbors(node.item())))
            #tmp = torch.tensor(list(self.graph_aa.neighbors(node.item())))
            #neighbors=np.hstack((neighbors, tmp))
            #neighbors = torch.cat((neighbors, tmp))
            neighbors = neighbors.int().to(device)
            #print(f"The neighbors of node {node} are {neighbors}")
            if neighbors.numel() ==0 :
                break
            p_walk = torch.zeros(neighbors.size(0), dtype=torch.float).to(device)
            end_time_4 = time.time()
            enu_neigh_time += end_time_4-start_time_4
            start_time_5 = time.time()
            #print(neighbors.size())
            for id, i in enumerate(neighbors):
                #p_walk[id] = P_nodes2nodes[int(node.item()),i]
                p_walk[id] = F.cosine_similarity(embedding[int(node.item())], embedding[i], dim=0)
                #p_walk[id] = torch.sum(embedding[int(node.item())]*embedding[i], dim=0)
                #norm_1 = torch.norm(embedding[int(node.item())], p=2, dim=0)
                #norm_2 = torch.norm(embedding[i], p=2, dim=0)
                #p_walk[id] = p_walk[id]/(norm_1*norm_2+1e-8)
                #p_walk[id] = cosine_similarity_matrix[int(node.item()),i]
            #p_walk[neighbors]=P_nodes2nodes[node, neighbors]
            #print(neighbors)
            p_walk = F.softmax(p_walk)
            #print(p_walk)
            #p_walk = np.array(p_walk.detach().numpy())
            #neighbors = np.array(neighbors)
            #dst = np.random.choice(neighbors, p=p_walk)
            #print(p_walk)
            end_time_5=time.time()
            random_gen += end_time_5-start_time_5
            dst = node
            tmp = torch.sum(walks==dst)
            while tmp<=1:
                #print(p_walk)
                dst = neighbors[torch.multinomial(p_walk, 1, replacement=True)]
                walks = torch.cat((walks, dst))
                break
                #print(f"the neighbors are :{neighbors}")
                #print(node, dst)
                #print(torch.sum(walks==dst))
                #print(walks)
            del p_walk
            del neighbors
            torch.cuda.empty_cache()
            #end_time_5=time.time()
            #random_gen += end_time_5-start_time_5
        end_time_2 = time.time()
        '''
        rw_temp = torch.zeros(self.n, dtype=torch.float).to(device)
        rw_temp.requires_grad = False
        walks = walks.reshape(walks.shape[0])
        rw_temp[walks.long()] = 1.0
        #print(walks.int())
        #for _ , i in enumerate(walks):
        #print(embedding.dtype)
        self.rw = embedding * rw_temp.reshape((self.n,1))
        '''
        
        '''
        for node in walks:
            node = int(node)
            self.rw[node]=self.gnn2(embedding[node])
        '''
        start_time_3 = time.time()
        walks_indice = F.one_hot(walks.long(), num_classes=self.n).sum(dim=0).reshape(self.n,1)
        sparse_index = torch.nonzero(walks_indice).t()
        
        #使用稀疏矩阵为什么还变慢了？？
        tmp = torch.zeros_like(embedding).to(device)
        tmp[sparse_index[0]] = embedding[sparse_index[0]]
        #tmp = sparse_walks_indice*embedding
        #pytorch的shape管理真是一言难尽。。。
        self.rw = self.gnn2(tmp).reshape(self.n)
        self.rw = F.softmax(self.rw / self.tau)
        end_time = time.time()
        self.cal_time=end_time-start_time
        
        torch.cuda.empty_cache()
        end_time_3 = time.time()
        #print(f"The time of random walk generation is {end_time-start_time}")
        #print(f"The time of first stage is {end_time_2-start_time_2}")
        #print(f"The time of second stage is {end_time_3-start_time_3}")
        #print(f"The time of enumerate neighbors is {enu_neigh_time}")
        #print(f"The time of random generation is {random_gen}")
        #print("\n")
        #print(f"The ranndom walks are: {walks}")
        #print(walks)
        return walks, self.rw
    
class LearnableRandomWalkModelV2(nn.Module):
    def __init__(self, n, feat_dim, hidden_dim, hidden_att_dim, output_dim, dropout, task_level, walk_len, tau): 
        super(LearnableRandomWalkModelV2, self).__init__()
        self.n = n
        self.graph_a = None
        self.graph_aa = None
        self.adj_a = None
        self.adj_aa = None
        self.query_edges = None
        self.tau = tau
        self.y = None
        self.path_feature = None
        self.mask = None
        self.walk_len = walk_len
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.hidden_dim = hidden_dim
        self.rw = None
        self.walks = None
        self.rw_grid = None
        self.label_grid = None
        self.joint_grid = None
        self.p_labels = None
        #self.tmp_embedding = None
        self.losses = None
        self.process = psutil.Process(os.getpid())
        
        self.embedding = None
        
        self.gnn1 = LRW_MLP(feat_dim, hidden_dim, hidden_dim, 2, dropout)
        self.gnn2 = nn.Linear(self.hidden_dim, 1)
        self.cosine_similarity_matrix = None

    def generate_random_walk(self, idx, device):
        self.walks = None
        self.rw = None
        self.walks = None
        self.rw_grid = None
        self.label_grid = None
        self.joint_grid = None
        #self.tmp_embedding = None
        start = torch.tensor(idx, dtype=torch.int).reshape(1).to(device)
        walks = torch.Tensor().to(device)
        walks = torch.cat((walks, start))
        for _ in range(self.walk_len):
            node = walks[-1]
            neighbors = torch.tensor(list(self.graph_a.neighbors(node.item()))).to(device)
            neighbors = neighbors.int()
            if neighbors.numel() ==0 :
                break
            p_walk = torch.zeros(neighbors.size(0), dtype=torch.float).to(device)
            for id, i in enumerate(neighbors):
                p_walk[id] = self.cosine_similarity_matrix[int(node.item()), i]
            p_walk = F.softmax(p_walk)
            dst = node
            tmps = torch.sum(walks==dst)
            while tmps<=1:
                dst = neighbors[torch.multinomial(p_walk, 1, replacement=True)]
                walks = torch.cat((walks, dst))
                break
            del tmps
            del dst
            del node
            del p_walk
            del neighbors
            torch.cuda.empty_cache()
        #walks = walks[1:]
        #walks_indice = F.one_hot(walks.long(), num_classes=self.n).sum(dim=0).reshape(self.n,1).to(device)
        #sparse_index = torch.nonzero(walks_indice).t()
        
        #使用稀疏矩阵为什么还变慢了？？
        #tmp = self.embedding*walks_indice
        #self.tmp_embedding = self.embedding[walks.long()]
        #tmp = sparse_walks_indice*embedding
        #pytorch的shape管理真是一言难尽。。。
        #print(f"The walks of {idx} is {walks}")
        rw = self.gnn2(self.embedding[walks.long()]).reshape(len(walks))
        rw = F.softmax(rw / self.tau)
        self.walks = walks.detach().cpu().clone()
        del walks
        del start
        #del walks_indice
        torch.cuda.empty_cache()
        return rw
    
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
    def loss(self, walks, rw, device):
        #rw = rw.cpu()
        #rw.requires_grad=True
        #print(rw.size(0))
        labels = self.y[walks.long()]
        labels = labels.to(device)
        self.device = device
        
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
        
        labels = labels.float().reshape(len(walks), 1)   
        rw = rw.reshape(len(walks), 1)     
        joint = torch.cat([rw,labels], dim=1).to(device)
        
        n_points = 10
        
        rw_grid = torch.linspace(rw.min().item(), rw.max().item(), n_points).reshape(-1, 1).to(device)
        joint_grid = torch.linspace(joint.min().item(), joint.max().item(), n_points).reshape(-1, 1).to(device)
        label_grid = torch.linspace(labels.min().item(), labels.max().item(), n_points).reshape(-1, 1).to(device)
        self.rw_grid = rw_grid
        self.joint_grid = joint_grid
        self.label_grid = label_grid
        p_rw = self.entropy(rw, self.rw_grid, bandwidth=1.0, n_points=n_points)
        p_labels = self.entropy(labels, self.label_grid, bandwidth=1.0, n_points=n_points)
        p_joint = self.entropy(joint, self.joint_grid, bandwidth=1.0, n_points=n_points)
        #print(self.p_labels)
        mi=(p_rw + p_labels - p_joint)
        del rw
        del joint
        del labels
        del rw_grid
        del label_grid
        del joint_grid
        del walks
        del self.walks
        del self.rw
        del self.rw_grid
        del self.label_grid
        del self.joint_grid
        torch.cuda.empty_cache()
        return -mi
    def forward(self, feature, device, train_idx, walk_time):
        if self.training:
            start_time = time.time()
            self.cosine_similarity_matrix = torch.zeros(self.n, self.n).to(device)
            #self.p_labels.to(device)
            self.embedding = self.gnn1(feature)
            self.cosine_similarity_matrix.to(device)
            #print(f"The memory of initial processing is {self.process.memory_info().rss / (1024**3)}")
            for i in range(self.n):
                for j in self.graph_a.neighbors(i):
                    #self.cosine_similarity_matrix[i,j]=F.cosine_similarity(self.embedding[i], self.embedding[j], dim=0)
                    #这里是如何找到梯度的？
                    self.cosine_similarity_matrix[i,j]=self.embedding[i].detach()@self.embedding[j].t().detach()
            #self.cosine_similarity_matrix = self.cosine_similarity_matrix.detach()
            #print(f"The memory of after similarity calculation is {self.process.memory_info().rss / (1024**3)}")
            self.rw = self.generate_random_walk(train_idx[0], device)
            #print(f"The memory of 1st random walk generation of node {train_idx[0].item()} is {self.process.memory_info().rss / (1024**3)}")
            self.losses = self.loss(self.walks, self.rw, device)
            self.losses = self.losses.unsqueeze_(0)
            #print(f"The memory of 1st loss calculation of {train_idx[0].item()} is {self.process.memory_info().rss / (1024**3)}")
            for idx in train_idx:
                if self.graph_a.neighbors(idx.item()) is None:
                    continue
                if idx==train_idx[0]:
                    for th in range (walk_time-1):
                        self.rw = self.generate_random_walk(idx, device)
                        #print(f"The memory of {(th+1)} random walk generation {idx.item()} is {self.process.memory_info().rss / (1024**3)}")
                        tmp_loss = self.loss(self.walks, self.rw, device)
                        #print(f"The memory of {(th+1)} loss calculation {idx.item()} is {self.process.memory_info().rss / (1024**3)}")
                        tmp_loss = tmp_loss.unsqueeze_(0)
                        self.losses = torch.cat((self.losses, tmp_loss), dim=0)
                else:
                    for th in range (walk_time):
                        self.rw = self.generate_random_walk(idx, device)
                        #print(f"The memory of {(th+1)} random walk generation {idx.item()} is {self.process.memory_info().rss / (1024**3)}")
                        tmp_loss = self.loss(self.walks, self.rw, device)
                        tmp_loss = tmp_loss.unsqueeze_(0)
                        #print(f"The memory of {(th+1)} loss calculation {idx.item()} is {self.process.memory_info().rss / (1024**3)}")
                        self.losses = torch.cat((self.losses, tmp_loss), dim=0)
            #print(self.losses)
            #print("a1")
            del self.cosine_similarity_matrix
            #print("a2")
            torch.cuda.empty_cache()
            return self.losses
        else:
            start_time = time.time()
            self.gnn1.to(device)
            self.gnn2.to(device)
            if self.cosine_similarity_matrix is None:
                self.cosine_similarity_matrix = torch.zeros(self.n, self.n).to(device)
                #self.p_labels.to(device)
                self.embedding = self.gnn1(feature)
                #print(f"The memory of initial processing is {self.process.memory_info().rss / (1024**3)}")
                for i in range(self.n):
                    for j in self.graph_a.neighbors(i):
                        #self.cosine_similarity_matrix[i,j]=F.cosine_similarity(self.embedding[i], self.embedding[j], dim=0)
                        #这里是如何找到梯度的？
                        self.cosine_similarity_matrix[i,j]=self.embedding[i].detach()@self.embedding[j].t().detach()
            #self.cosine_similarity_matrix = self.cosine_similarity_matrix.detach()
            #print(f"The memory of after similarity calculation is {self.process.memory_info().rss / (1024**3)}")
            self.rw = self.generate_random_walk(train_idx, device)
            del self.rw_grid
            del self.label_grid
            del self.joint_grid
            torch.cuda.empty_cache()
            return self.walks, self.rw
    
class LRW_MLP(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout):
        super(LRW_MLP, self).__init__()
        self.lins = torch.nn.ModuleList()
        self.bns = torch.nn.ModuleList()
        if num_layers == 1:
            # just linear layer i.e. logistic regression
            self.lins.append(torch.nn.Linear(in_channels, out_channels))
        else:
            self.lins.append(torch.nn.Linear(in_channels, hidden_channels))
            self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
            for _ in range(num_layers - 2):
                self.lins.append(torch.nn.Linear(hidden_channels, hidden_channels))
                self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
            self.lins.append(torch.nn.Linear(hidden_channels, out_channels))

        self.dropout = dropout

    def reset_parameters(self):
        for lin in self.lins:
            lin.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()

    def forward(self, x, query_edges=None):
        if query_edges is not None:
            x = torch.cat((x[query_edges[:, 0]], x[query_edges[:, 1]]), dim=-1)
        for i, lin in enumerate(self.lins[:-1]):
            x = lin(x)
            x = nn.functional.relu(x, inplace=True)
            x = self.bns[i](x)
            x = nn.functional.dropout(x, p=self.dropout, training=self.training)
        x = self.lins[-1](x)

        return x