import math
import numpy as np
import random
from typing import Optional, Tuple

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch.autograd import Variable
from torch.nn import Linear, ModuleList, Sequential, BatchNorm1d, ReLU
from torch.nn import Parameter

import torch_geometric.transforms as T
from torch_geometric.nn import JumpingKnowledge
from torch_geometric.nn import MessagePassing, APPNP
from torch_geometric.nn import GATConv, GCNConv, ChebConv, SAGEConv, SGConv, GMMConv, GraphConv
from torch_geometric.nn.models import GraphSAGE, GIN, GAT
from torch_geometric.nn.inits import glorot, zeros
from torch_geometric.typing import Adj, OptTensor, PairTensor
from torch_geometric.utils.num_nodes import maybe_num_nodes
from torch_geometric.utils import add_remaining_self_loops

from .utils import MLP
from torch_sparse import SparseTensor, matmul
from torch_scatter import scatter_add
from .utils import sparse_to_torch_sparse_tensor

class A2DUG(torch.nn.Module):
    def __init__(self, args, nlayers):
        super(A2DUG, self).__init__()
        self.num_nodes = args.num_nodes
        self.in_channels = args.in_channels
        self.out_channels = args.out_channels
        self.num_edge_layers = args.num_edge_layers
        self.wo_agg = args.wo_agg
        self.wo_mlp = args.wo_mlp
        self.wo_undirected = args.wo_undirected
        self.wo_directed = args.wo_directed
        self.wo_adj = args.wo_adj
        self.wo_transpose = args.wo_transpose
        self.nlayers = nlayers
        
        self.total_layers = 0
        nAGG = 0
        if not self.wo_agg:
            if not self.wo_undirected:
                self.mlp_agg = MLP(self.in_channels*nlayers*2, args.hidden, args.hidden, args.num_agg_layers, dropout=0)
                nAGG += 1
            if not self.wo_directed:
                self.mlp_agg_di = MLP(self.in_channels*nlayers*2, args.hidden, args.hidden, args.num_agg_layers, dropout=0)
                nAGG += 1
                if not self.wo_transpose:
                    self.mlp_agg_di_t = MLP(self.in_channels*nlayers*2, args.hidden, args.hidden, args.num_agg_layers, dropout=0)
                    nAGG += 1        
        nMLP=0
        if not self.wo_mlp:
            self.mlpX = MLP(self.in_channels, args.hidden, args.hidden, args.num_node_layers, dropout=0)
            nMLP += 1
        nADJ=0
        if not self.wo_adj:
            if not self.wo_undirected:
                self.mlpA = MLP(self.num_nodes, args.hidden, args.hidden, args.num_edge_layers, dropout=0)
                nADJ += 1
            if not self.wo_directed:
                self.mlpA_di = MLP(self.num_nodes, args.hidden, args.hidden, args.num_edge_layers, dropout=0)
                nADJ += 1
                if not self.wo_transpose:
                    self.mlpA_di_t = MLP(self.num_nodes, args.hidden, args.hidden, args.num_edge_layers, dropout=0)
                    nADJ += 1
        
        self.mlp_final = MLP(args.hidden*(nAGG+nMLP+nADJ), args.hidden, self.out_channels, args.final_layers, dropout=args.dropout)
        self.A = None
        
        self.sm = nn.Softmax(dim=0)
        self.sm_x = nn.Softmax(dim=1)            

    def reset_parameters(self):	
        self.mlpA.reset_parameters()	
        self.mlpX.reset_parameters()
        self.W.reset_parameters()
        self.mlp_final.reset_parameters()	
        
    def encoder(self, x, A, A_di, A_di_t, list_adj, device, st=0, end=0, edge_weight=None):
        x = x[st:end].to(device)
        A_di = A_di[st:end].to_torch_sparse_coo_tensor().to(device)
        if not self.wo_transpose:
            A_di_t = A_di_t[st:end].to_torch_sparse_coo_tensor().to(device)
        A = A[st:end]
        A = sparse_to_torch_sparse_tensor(A).to(device)

        out = []
        
        ## including codes for ablation study ##
        if not self.wo_mlp:
            xX = self.mlpX(x, input_tensor=True)
            out.append(xX)
        if not self.wo_adj:
            if not self.wo_undirected:
                xA = self.mlpA(A, input_tensor=True)
                out.append(xA)
            if not self.wo_directed:
                xA_di = self.mlpA_di(A_di, input_tensor=True)
                out.append(xA_di)
                if not self.wo_transpose:
                    xA_di_t = self.mlpA_di_t(A_di_t, input_tensor=True)
                    out.append(xA_di_t)
        if not self.wo_agg:
            if not self.wo_undirected:
                mat = []
                for i in range(self.nlayers*2): 
                    mat.append(list_adj[i][st:end].to(device))
                mat = torch.concat(mat, axis=1)
                out.append(self.mlp_agg(mat, input_tensor=True))
            if not self.wo_directed:
                mat = []
                for i in range(self.nlayers*2):
                    mat.append(list_adj[self.nlayers*2+i][st:end].to(device))
                mat = torch.concat(mat, axis=1)
                out.append(self.mlp_agg_di(mat, input_tensor=True))
                if not self.wo_transpose:
                    mat = []
                    for i in range(self.nlayers*2):
                        mat.append(list_adj[self.nlayers*4+i][st:end].to(device))
                    mat = torch.concat(mat, axis=1)
                    out.append(self.mlp_agg_di_t(mat, input_tensor=True))           
        agg_out = torch.concat(out, axis=1)
        return agg_out
    
    def forward(self, x, A, A_di, A_di_t, list_adj, device, st=0, end=0, edge_weight=None):
        x = self.encoder(x, A, A_di, A_di_t, list_adj, device, st=st, end=end)
        x = F.relu(x)
        x = self.mlp_final(x, input_tensor=True)
        return F.log_softmax(x, dim=1), F.softmax(x, dim=1)