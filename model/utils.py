import torch
from torch_sparse import mul
import torch.nn as nn
from torch_sparse import sum as sparsesum
from torch_geometric.nn.conv.gcn_conv import gcn_norm
import torch_geometric
from torch_sparse import SparseTensor
import torch
import torch.nn.functional as F
import math
import warnings
import numpy as np
import torch.nn.init as init
from torch import Tensor
import scipy.sparse as sp
from torch_geometric.nn import MessagePassing
from torch.nn import Parameter, Linear
import os
from ctypes import c_int
from torch_sparse import coalesce
from scipy.sparse import csr_matrix
from torch_scatter import scatter_add
from scipy.sparse.linalg import eigsh
from torch_geometric.utils import add_self_loops, to_scipy_sparse_matrix, get_laplacian, to_undirected
from torch_geometric.data import Data
from torch_geometric.utils.convert import to_networkx, from_networkx
import networkx as nx
import platform
from scipy.special import comb
# from model.utils import scipy_sparse_mat_to_torch_sparse_tensor
import os.path as osp
import numpy.ctypeslib as ctl
import pickle as pk
from scipy.sparse import coo_matrix
from torch_geometric.datasets import WebKB, WikipediaNetwork, WikiCS

def row_norm(adj):
    """
    Applies the row-wise normalization:
        \mathbf{D}_{out}^{-1} \mathbf{A}
    """
    row_sum = sparsesum(adj, dim=1)

    return mul(adj, 1 / row_sum.view(-1, 1))


def directed_norm(adj):
    """
    Applies the normalization for directed graphs:
        \mathbf{D}_{out}^{-1/2} \mathbf{A} \mathbf{D}_{in}^{-1/2}.
    """
    in_deg = sparsesum(adj, dim=0)
    in_deg_inv_sqrt = in_deg.pow_(-0.5)
    in_deg_inv_sqrt.masked_fill_(in_deg_inv_sqrt == float("inf"), 0.0)

    out_deg = sparsesum(adj, dim=1)
    out_deg_inv_sqrt = out_deg.pow_(-0.5)
    out_deg_inv_sqrt.masked_fill_(out_deg_inv_sqrt == float("inf"), 0.0)

    adj = mul(adj, out_deg_inv_sqrt.view(-1, 1))
    adj = mul(adj, in_deg_inv_sqrt.view(1, -1))
    return adj


def get_norm_adj(adj, norm):
    if norm == "sym":
        return gcn_norm(adj, add_self_loops=False)
    elif norm == "row":
        return row_norm(adj)
    elif norm == "dir":
        return directed_norm(adj)
    else:
        raise ValueError(f"{norm} normalization is not supported")


def get_mask(idx, num_nodes):
    """
    Given a tensor of ids and a number of nodes, return a boolean mask of size num_nodes which is set to True at indices
    in `idx`, and to False for other indices.
    """
    mask = torch.zeros(num_nodes, dtype=torch.bool)
    mask[idx] = 1
    return mask


def get_adj(edge_index, num_nodes, graph_type="directed"):
    """
    Return the type of adjacency matrix specified by `graph_type` as sparse tensor.
    """
    if graph_type == "transpose":
        edge_index = torch.stack([edge_index[1], edge_index[0]])
    elif graph_type == "undirected":
        edge_index = torch_geometric.utils.to_undirected(edge_index)
    elif graph_type == "directed":
        pass
    else:
        raise ValueError(f"{graph_type} is not a valid graph type")

    value = torch.ones((edge_index.size(1),), device=edge_index.device)
    return SparseTensor(row=edge_index[0], col=edge_index[1], value=value, sparse_sizes=(num_nodes, num_nodes))


def compute_unidirectional_edges_ratio(edge_index):
    num_directed_edges = edge_index.shape[1]
    num_undirected_edges = torch_geometric.utils.to_undirected(edge_index).shape[1]

    num_unidirectional = num_undirected_edges - num_directed_edges

    return (num_unidirectional / (num_undirected_edges / 2)) * 100


def complex_kaiming_uniform_(tensor: Tensor, a: float = 0., mode: str = 'fan_in', nonlinearity: str = 'leaky_relu'):
    if tensor.is_complex():
        fan = init._calculate_correct_fan(tensor, mode)
        gain = init.calculate_gain(nonlinearity, a)
        sigma = gain / math.sqrt(float(fan))
        magnitude = torch.from_numpy(np.random.rayleigh(scale=sigma, size=tensor.size()))
        with torch.no_grad():
            phase = tensor.real.uniform_(-math.pi, math.pi).type(tensor.type())
            phase.mul_(1j)
            phase.exp_()
            phase.mul_(magnitude)
            tensor.zero_()
            return tensor.add_(phase)
    else:
        return init.kaiming_uniform_(tensor=tensor, a=a, mode=mode, nonlinearity=nonlinearity)
    
def r_gteu(input: Tensor, inplace: bool = False) -> Tensor:
    if input.is_complex():
        if torch.equal(input.real, torch.zeros_like(input.real)):
            return tanh_exp(input=input.imag, inplace=inplace)
        else:
            if inplace:
                input = torch.mul(input.real, torch.tanh(torch.exp(input.imag)))
                return input
            else:
                r_gteu = torch.mul(input.real, torch.tanh(torch.exp(input.imag)))
                return r_gteu
    else:
        return tanh_exp(input=input, inplace=inplace)
    
def tanh_exp(input: Tensor, inplace: bool = False) -> Tensor:
    if inplace:
        input = torch.mul(input, torch.tanh(torch.exp(input))).type(input.type())
        return input
    else:
        tanh_exp = torch.mul(input, torch.tanh(torch.exp(input))).type(input.type())
        return tanh_exp
    
    
def cosh(x, clamp=15):
    return x.clamp(-clamp, clamp).cosh()


def sinh(x, clamp=15):
    return x.clamp(-clamp, clamp).sinh()


def tanh(x, clamp=15):
    return x.clamp(-clamp, clamp).tanh()


def arcosh(x):
    return Arcosh.apply(x)


def arsinh(x):
    return Arsinh.apply(x)


def artanh(x):
    return Artanh.apply(x)


class Artanh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        x = x.clamp(-1 + 1e-15, 1 - 1e-15)
        ctx.save_for_backward(x)
        z = x.double()
        return (torch.log_(1 + z).sub_(torch.log_(1 - z))).mul_(0.5).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        return grad_output / (1 - input ** 2)


class Arsinh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        z = x.double()
        return (z + torch.sqrt_(1 + z.pow(2))).clamp_min_(1e-15).log_().to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        return grad_output / (1 + input ** 2) ** 0.5


class Arcosh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        x = x.clamp(min=1.0 + 1e-15)
        ctx.save_for_backward(x)
        z = x.double()
        return (z + torch.sqrt_(z.pow(2) - 1)).clamp_min_(1e-15).log_().to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        return grad_output / (input ** 2 - 1) ** 0.5

def get_dim_act_curv(args):
    if not args.act:
        act = lambda x: x
    else:
        act = F.relu
    acts = [act] * (args.num_layers - 1)
    dims = [args.feat_dim] + ([args.hidden] * (args.num_layers - 1)) 
    dims += [args.dim]
    acts += [act]
    n_curvatures = args.num_layers  
    if args.c is None:
        curvatures = [nn.Parameter(torch.Tensor([1.])) for _ in range(n_curvatures)]
    else:
        curvatures = [torch.tensor([args.c]) for _ in range(n_curvatures)]
        if not args.cuda == -1:
            curvatures = [curv.to(args.device) for curv in curvatures]
    return dims, acts, curvatures

def normalize(mx):
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    sparse_mx = sparse_mx.tocoo()
    indices = torch.from_numpy(
            np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64)
    )
    values = torch.Tensor(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)


def scipy_sparse_mat_to_torch_sparse_tensor(sparse_mx):
    """
    将scipy的sparse matrix转换成torch的sparse tensor.
    """
    if not isinstance(sparse_mx, sp.coo_matrix):
        sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse_coo_tensor(indices, values, shape)



# digea
def reset(nn):
    def _reset(item):
        if hasattr(item, 'reset_parameters'):
            item.reset_parameters()

    if nn is not None:
        if hasattr(nn, 'children') and len(list(nn.children())) > 0:
            for item in nn.children():
                _reset(item)
        else:
            _reset(nn)


class DirectedGCNConv(MessagePassing):
    def __init__(self, in_channels, out_channels, alpha=1.0, beta=0.0, self_loops=True, adaptive=False):
        super(DirectedGCNConv, self).__init__(aggr='add')
        self.lin = torch.nn.Linear(in_channels, out_channels)

        # if adaptive is True:
        #     self.alpha = torch.nn.Parameter(torch.Tensor([alpha]))
        #     self.beta  = torch.nn.Parameter(torch.Tensor([beta]))
        # else:
        #     self.alpha      = alpha
        #     self.beta       = beta

        self.alpha      = alpha
        self.beta       = beta

        self.self_loops = self_loops
        self.adaptive   = adaptive
        
    def forward(self, x, edge_index):
        if x is None:
            raise ValueError("Error: x is None in DirectedGCNConv.forward()")
        if edge_index is None:
            raise ValueError("Error: edge_index is None in DirectedGCNConv.forward()")

        x = self.lin(x)  # 线性变换
        return x
        
class SourceGCNConvEncoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, alpha=1.0, beta=0.0, self_loops=True, adaptive=False):
        super(SourceGCNConvEncoder, self).__init__()
        self.conv1 = DirectedGCNConv(in_channels, hidden_channels, alpha, beta, self_loops, adaptive)
        self.conv2 = DirectedGCNConv(hidden_channels, out_channels, alpha, beta, self_loops, adaptive)
        

    def forward(self, x, edge_index):
        #print(f"SourceGCNConvEncoder.forward() - Before conv1, x: {x.shape}, edge_index: {edge_index.shape}")
        x = self.conv1(x, edge_index)
        #print(f"After conv1 - x: {x.shape}")
        x = F.relu(x)
        # x = self.conv1(x, edge_index)
        
        # x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, torch.flip(edge_index, [0]))

        return x

class TargetGCNConvEncoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, alpha=1.0, beta=0.0, self_loops=True, adaptive=False):
        super(TargetGCNConvEncoder, self).__init__()
        self.conv1 = DirectedGCNConv(in_channels, hidden_channels, alpha, beta, self_loops, adaptive)
        self.conv2 = DirectedGCNConv(hidden_channels, out_channels, alpha, beta, self_loops, adaptive)
        

    def forward(self, x, edge_index):
        #print(f"TargetGCNConvEncoder.forward() - x: {x}, edge_index: {edge_index}")
        x = F.relu(self.conv1(x, torch.flip(edge_index, [0])))
        #print(f"After conv1 - x: {x}")
        # x = self.conv1(x, torch.flip(edge_index, [0]))

        # x = F.dropout(x, p=0.5, training=self.training) 
        x = self.conv2(x, edge_index)

        return x
    
class DirectedInnerProductDecoder(torch.nn.Module):
    def forward(self, s, t, edge_index, sigmoid=True):
        value = (s[edge_index[0]] * t[edge_index[1]]).sum(dim=1)
        return torch.sigmoid(value) if sigmoid else value

    def forward_all(self, s, t, sigmoid=True):
        adj = torch.matmul(s, t.t())
        return torch.sigmoid(adj) if sigmoid else adj
    
    
class DirectedGCNConvEncoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, alpha=1.0, beta=0.0, self_loops=True, adaptive=False):
        super(DirectedGCNConvEncoder, self).__init__()
        self.source_conv = SourceGCNConvEncoder(in_channels, hidden_channels, out_channels, alpha, beta, self_loops, adaptive)
        self.target_conv = TargetGCNConvEncoder(in_channels, hidden_channels, out_channels, alpha, beta, self_loops, adaptive)

    def forward(self, s, t, edge_index):
        #print(f"DirectedGCNConvEncoder.forward() - s: {s}, t: {t}, edge_index: {edge_index}")
        s = self.source_conv(s, edge_index)
        t = self.target_conv(t, edge_index)
        return s, t

# A2DUG用到的工具
class MLP(torch.nn.Module):
    """ adapted from https://github.com/CUAI/CorrectAndSmooth/blob/master/gen_models.py """
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers,
                 dropout=.5):
        super(MLP, self).__init__()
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

    def forward(self, data, input_tensor=False):
        if not input_tensor:
            x = data.graph['node_feat']
        else:
            x = data
        for i, lin in enumerate(self.lins[:-1]):
            x = lin(x)
            x = F.relu(x, inplace=True)
            x = self.bns[i](x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lins[-1](x)
        return x
    
    
    
    
    
# ADPA(pxy)
def adj_to_directed_ADPA_norm(adj, r):
    num_nodes = adj.shape[0]
    adj_t = adj.T
    adj_aa = adj @ adj
    adj_atat = adj_t @ adj_t
    adj_aat = adj @ adj_t
    adj_ata = adj_t @ adj

    adj = adj+sp.eye(adj.shape[0])
    adj_t = adj_t+sp.eye(adj_t.shape[0])

    degrees_a = np.array(adj.sum(1))
    degrees_at = np.array(adj_t.sum(1))
    degrees_aa = np.array(adj_aa.sum(1))
    degrees_aat = np.array(adj_aat.sum(1))
    degrees_ata = np.array(adj_ata.sum(1))
    degrees_atat = np.array(adj_atat.sum(1))
    degrees_a = np.where(degrees_a == 0, 1e-10, degrees_a)
    degrees_at = np.where(degrees_at == 0, 1e-10, degrees_at)
    degrees_aa = np.where(degrees_aa == 0, 1e-10, degrees_aa)
    degrees_aat = np.where(degrees_aat == 0, 1e-10, degrees_aat)
    degrees_ata = np.where(degrees_ata == 0, 1e-10, degrees_ata)
    degrees_atat = np.where(degrees_atat == 0, 1e-10, degrees_atat)
    
    r_inv_sqrt_left = np.power(degrees_a, r - 1).flatten()
    r_inv_sqrt_left[np.isinf(r_inv_sqrt_left)] = 0.
    r_mat_inv_sqrt_left = sp.diags(r_inv_sqrt_left)
    r_inv_sqrt_right = np.power(degrees_a, -r).flatten()
    r_inv_sqrt_right[np.isinf(r_inv_sqrt_right)] = 0.
    r_mat_inv_sqrt_right = sp.diags(r_inv_sqrt_right)
    adj_normalized = r_mat_inv_sqrt_left @ adj @ r_mat_inv_sqrt_right

    r_inv_sqrt_left = np.power(degrees_at, r - 1).flatten()
    r_inv_sqrt_left[np.isinf(r_inv_sqrt_left)] = 0.
    r_mat_inv_sqrt_left = sp.diags(r_inv_sqrt_left)
    r_inv_sqrt_right = np.power(degrees_at, -r).flatten()
    r_inv_sqrt_right[np.isinf(r_inv_sqrt_right)] = 0.
    r_mat_inv_sqrt_right = sp.diags(r_inv_sqrt_right)
    adj_t_normalized = r_mat_inv_sqrt_left @ adj_t @ r_mat_inv_sqrt_right

    r_inv_sqrt_left = np.power(degrees_aa, r - 1).flatten()
    r_inv_sqrt_left[np.isinf(r_inv_sqrt_left)] = 0.
    r_mat_inv_sqrt_left = sp.diags(r_inv_sqrt_left)
    r_inv_sqrt_right = np.power(degrees_aa, -r).flatten()
    r_inv_sqrt_right[np.isinf(r_inv_sqrt_right)] = 0.
    r_mat_inv_sqrt_right = sp.diags(r_inv_sqrt_right)
    adj_aa_normalized = r_mat_inv_sqrt_left @ adj_aa @ r_mat_inv_sqrt_right

    r_inv_sqrt_left = np.power(degrees_aat, r - 1).flatten()
    r_inv_sqrt_left[np.isinf(r_inv_sqrt_left)] = 0.
    r_mat_inv_sqrt_left = sp.diags(r_inv_sqrt_left)
    r_inv_sqrt_right = np.power(degrees_aat, -r).flatten()
    r_inv_sqrt_right[np.isinf(r_inv_sqrt_right)] = 0.
    r_mat_inv_sqrt_right = sp.diags(r_inv_sqrt_right)
    adj_aat_normalized = r_mat_inv_sqrt_left @ adj_aat @ r_mat_inv_sqrt_right

    r_inv_sqrt_left = np.power(degrees_ata, r - 1).flatten()
    r_inv_sqrt_left[np.isinf(r_inv_sqrt_left)] = 0.
    r_mat_inv_sqrt_left = sp.diags(r_inv_sqrt_left)
    r_inv_sqrt_right = np.power(degrees_ata, -r).flatten()
    r_inv_sqrt_right[np.isinf(r_inv_sqrt_right)] = 0.
    r_mat_inv_sqrt_right = sp.diags(r_inv_sqrt_right)
    adj_ata_normalized = r_mat_inv_sqrt_left @ adj_ata @ r_mat_inv_sqrt_right

    r_inv_sqrt_left = np.power(degrees_atat, r - 1).flatten()
    r_inv_sqrt_left[np.isinf(r_inv_sqrt_left)] = 0.
    r_mat_inv_sqrt_left = sp.diags(r_inv_sqrt_left)
    r_inv_sqrt_right = np.power(degrees_atat, -r).flatten()
    r_inv_sqrt_right[np.isinf(r_inv_sqrt_right)] = 0.
    r_mat_inv_sqrt_right = sp.diags(r_inv_sqrt_right)
    adj_atat_normalized = r_mat_inv_sqrt_left @ adj_atat @ r_mat_inv_sqrt_right

    adj_normalized, adj_t_normalized, adj_aa_normalized, adj_aat_normalized, adj_ata_normalized, adj_atat_normalized = \
        adj_normalized.tocsr(), adj_t_normalized.tocsr(), adj_aa_normalized.tocsr(), adj_aat_normalized.tocsr(), adj_ata_normalized.tocsr(), adj_atat_normalized.tocsr()

    return adj_normalized, adj_t_normalized, adj_aa_normalized, adj_aat_normalized, adj_ata_normalized, adj_atat_normalized
    
def one_dim_weighted_add(feat_list, weight_list):
    if not isinstance(feat_list, list) or not isinstance(weight_list, Tensor):
        raise TypeError("This function is designed for list(feature) and tensor(weight)!")
    elif len(feat_list) != weight_list.shape[0]:
        raise ValueError("The feature list and the weight list have different lengths!")
    elif len(weight_list.shape) != 1:
        raise ValueError("The weight list should be a 1d tensor!")

    feat_shape = feat_list[0].shape
    feat_reshape = torch.vstack([feat.view(1, -1).squeeze(0) for feat in feat_list])
    weighted_feat = (feat_reshape * weight_list.view(-1, 1)).sum(dim=0).view(feat_shape)
    return weighted_feat

def two_dim_weighted_add(feat_list, weight_list):
    if not isinstance(feat_list, list) or not isinstance(weight_list, Tensor):
        raise TypeError("This function is designed for list(feature) and tensor(weight)!")
    elif len(feat_list) != weight_list.shape[1]:
        raise ValueError("The feature list and the weight list have different lengths!")
    elif len(weight_list.shape) != 2:
        raise ValueError("The weight list should be a 2d tensor!")

    feat_reshape = torch.stack(feat_list, dim=2)
    weight_reshape = weight_list.unsqueeze(dim=2)
    # 确保输入张量是浮点类型
    if feat_reshape.dtype != torch.float:
        feat_reshape = feat_reshape.float()
    if weight_reshape.dtype != torch.float:
        weight_reshape = weight_reshape.float()
    weighted_feat = torch.bmm(feat_reshape, weight_reshape).squeeze(dim=2)
    return weighted_feat


class ADPAGraphOp:
    def __init__(self, feat_dim, hidden_dim, prop_steps, r=None):
        self.prop_steps = prop_steps
        self.r = r
        self.adj = None
        self.adj_t = None
        self.adj_aa = None
        self.adj_atat = None
        self.adj_aat = None
        self.adj_ata = None
        
        self.lamda = 1.0
        self.weight_decay = []

    def construct_adj(self, adj):
        raise NotImplementedError

    def propagate(self, adj, feature):
        self.adj, self.adj_t, self.adj_aa, self.adj_aat, self.adj_ata, self.adj_atat = self.construct_adj(adj)

        if not isinstance(adj, sp.csr_matrix):
            raise TypeError("The adjacency matrix must be a scipy csr sparse matrix!")
        elif not isinstance(feature, np.ndarray):
            if isinstance(feature, Tensor):
                feature = feature.numpy()
            else:
                raise TypeError("The feature matrix must be a numpy.ndarray!")
        elif self.adj.shape[1] != feature.shape[0] or self.adj_t.shape[1] != feature.shape[0] or self.adj_aat.shape[1] != feature.shape[0] or self.adj_ata.shape[1] != feature.shape[0] or self.adj_aa.shape[1] != feature.shape[0] or self.adj_atat.shape[1] != feature.shape[0]:
            raise ValueError("Dimension mismatch detected for the adjacency and the feature matrix!")

        self.adj = scipy_sparse_mat_to_torch_sparse_tensor(self.adj)
        self.adj_t = scipy_sparse_mat_to_torch_sparse_tensor(self.adj_t)
        self.adj_aa = scipy_sparse_mat_to_torch_sparse_tensor(self.adj_aa)
        self.adj_aat = scipy_sparse_mat_to_torch_sparse_tensor(self.adj_aat)
        self.adj_ata = scipy_sparse_mat_to_torch_sparse_tensor(self.adj_ata)
        self.adj_atat = scipy_sparse_mat_to_torch_sparse_tensor(self.adj_atat)

        feature = torch.FloatTensor(feature)

        original_feat_list = [feature]
        a_prop_feat_list = [feature]
        at_prop_feat_list = [feature]
        aa_prop_feat_list = [feature]
        atat_prop_feat_list = [feature]
        aat_prop_feat_list = [feature]
        ata_prop_feat_list = [feature]

        for iterate in range(self.prop_steps):
            self.weight_decay.append( np.log(self.lamda / (iterate+1))+1+1e-6 )

        for iterate in range(self.prop_steps):
            a_feat_temp = self.adj @ (self.weight_decay[iterate] * a_prop_feat_list[-1])
            at_feat_temp = self.adj_t @ (self.weight_decay[iterate] * at_prop_feat_list[-1])
            aa_feat_temp = self.adj_aa @ (self.weight_decay[iterate] * aa_prop_feat_list[-1])
            atat_feat_temp = self.adj_atat @ (self.weight_decay[iterate] * atat_prop_feat_list[-1])
            aat_feat_temp = self.adj_aat @ (self.weight_decay[iterate] * aat_prop_feat_list[-1])
            ata_feat_temp = self.adj_ata @ (self.weight_decay[iterate] * ata_prop_feat_list[-1])
            original_feat_temp = original_feat_list[-1]
        
            original_feat_list.append(original_feat_temp)
            a_prop_feat_list.append(a_feat_temp)
            at_prop_feat_list.append(at_feat_temp)
            aa_prop_feat_list.append(aa_feat_temp)
            aat_prop_feat_list.append(aat_feat_temp)
            ata_prop_feat_list.append(ata_feat_temp)
            atat_prop_feat_list.append(atat_feat_temp)

        return [torch.FloatTensor(feat) for feat in original_feat_list], \
            [torch.FloatTensor(feat) for feat in a_prop_feat_list], \
            [torch.FloatTensor(feat) for feat in at_prop_feat_list], \
            [torch.FloatTensor(feat) for feat in aa_prop_feat_list], \
            [torch.FloatTensor(feat) for feat in aat_prop_feat_list], \
            [torch.FloatTensor(feat) for feat in ata_prop_feat_list], \
            [torch.FloatTensor(feat) for feat in atat_prop_feat_list]
            

class ADPABaseMessageOp(nn.Module):
    def __init__(self, start=None, end=None):
        super(ADPABaseMessageOp, self).__init__()
        self._aggr_type = None
        self.start, self.end = start, end

    @property
    def aggr_type(self):
        return self.aggr_type

    def combine(self, original_feat_list, a_feat_list, at_feat_list, aa_feat_list, aat_feat_list, ata_feat_list, atat_feat_list):
        return NotImplementedError

    def aggregate(self, original_feat_list, a_feat_list, at_feat_list, aa_feat_list, aat_feat_list, ata_feat_list, atat_feat_list):
        if not isinstance(a_feat_list, list) or not isinstance(at_feat_list, list) or not isinstance(aa_feat_list, list) or not isinstance(aat_feat_list, list) or not isinstance(ata_feat_list, list) or not isinstance(atat_feat_list, list):
            return TypeError("The input must be a list consists of feature matrices!")
        for feat in a_feat_list:
            if not isinstance(feat, Tensor):
                raise TypeError("The feature matrices must be tensors!")

        return self.combine(original_feat_list, a_feat_list, at_feat_list, aa_feat_list, aat_feat_list, ata_feat_list, atat_feat_list)    

class DirADPAGraphOp(ADPAGraphOp):
    def __init__(self, feat_dim, hidden_dim, prop_steps, r=0.5):
        super(DirADPAGraphOp, self).__init__(feat_dim, hidden_dim, prop_steps, r)
        self.r = r

    def construct_adj(self, adj):
        adj = adj.tocoo()
        adj_normalized, adj_t_normalized, adj_aa_normalized, adj_aat_normalized, adj_ata_normalized, adj_atat_normalized = adj_to_directed_ADPA_norm(adj, self.r)
        return adj_normalized, adj_t_normalized, adj_aa_normalized, adj_aat_normalized, adj_ata_normalized, adj_atat_normalized

class ADPAMessageOp(ADPABaseMessageOp):
    def __init__(self, start, end, *args):
        super(ADPAMessageOp, self).__init__(start, end)
        self._aggr_type = "learnable_weighted"
        #attention mechanisms: original, simple, gate, ori_ref, none
        self.use_attention="original"
        self.learnable_weight = None

        if len(args) != 3:
            raise ValueError(
                "Invalid parameter numbers for the learnable weighted aggregator!")
        prop_steps, feat_dim, hidden_dim = args[0], args[1], args[2]
        
        if self.use_attention=="simple":
            self.a_learnable_weight = Parameter(torch.FloatTensor(1, prop_steps+1).view(-1))
            self.at_learnable_weight = Parameter(torch.FloatTensor(1, prop_steps+1).view(-1))
            self.aa_learnable_weight = Parameter(torch.FloatTensor(1, prop_steps+1).view(-1))
            self.aat_learnable_weight = Parameter(torch.FloatTensor(1, prop_steps+1).view(-1))
            self.ata_learnable_weight = Parameter(torch.FloatTensor(1, prop_steps+1).view(-1))
            self.atat_learnable_weight = Parameter(torch.FloatTensor(1, prop_steps+1).view(-1))
        
        elif self.use_attention=="gate":
            self.a_learnable_weight = Linear(feat_dim, 1)
            self.at_learnable_weight = Linear(feat_dim, 1)
            self.aa_learnable_weight = Linear(feat_dim, 1)
            self.aat_learnable_weight = Linear(feat_dim, 1)
            self.ata_learnable_weight = Linear(feat_dim, 1)
            self.atat_learnable_weight = Linear(feat_dim, 1)
            
        elif self.use_attention=="ori_ref":
            self.a_learnable_weight = Linear(feat_dim + feat_dim, 1)
            self.at_learnable_weight = Linear(feat_dim + feat_dim, 1)
            self.aa_learnable_weight = Linear(feat_dim + feat_dim, 1)
            self.aat_learnable_weight = Linear(feat_dim + feat_dim, 1)
            self.ata_learnable_weight = Linear(feat_dim + feat_dim, 1)
            self.atat_learnable_weight = Linear(feat_dim + feat_dim, 1)
            
        else:
            self.a_learnable_weight = Linear(
            feat_dim+ (prop_steps + 1) * feat_dim, 1)
            self.at_learnable_weight = Linear(
            feat_dim+ (prop_steps + 1) * feat_dim, 1)
            self.aa_learnable_weight = Linear(
            feat_dim+ (prop_steps + 1) * feat_dim, 1)
            self.aat_learnable_weight = Linear(
            feat_dim+ (prop_steps + 1) * feat_dim, 1)
            self.ata_learnable_weight = Linear(
            feat_dim+ (prop_steps + 1) * feat_dim, 1)
            self.atat_learnable_weight = Linear(
            feat_dim+ (prop_steps + 1) * feat_dim, 1)
            self.apat_learnable_weight = Linear(
            feat_dim+ (prop_steps + 1) * feat_dim, 1)
        

    def original_attention(self, feat_list, learnable_weight):
    
        reference_feat = torch.hstack(feat_list).repeat(
                self.end - self.start, 1)
        adopted_feat_list = torch.hstack(
            (reference_feat, torch.vstack(feat_list[self.start:self.end])))
        adopted_feat_list = adopted_feat_list.float()  # 确保特征是 Float 类型
        weight_list = F.softmax(
            torch.sigmoid(learnable_weight(adopted_feat_list).view(-1, self.end - self.start)), dim=1)
        weighted_feat = two_dim_weighted_add(
                feat_list[self.start:self.end], weight_list=weight_list)
        
        return weighted_feat
        
    def simple_attention(self, feat_list, learnable_weight):
        weight_list = F.softmax(torch.sigmoid(
                learnable_weight[self.start:self.end]), dim=0)
        weighted_feat = one_dim_weighted_add(
                feat_list[self.start:self.end], weight_list=weight_list)
                
        return weighted_feat
                
    def gate_attention(self, feat_list, learnable_weight):
        adopted_feat_list = torch.vstack(feat_list[self.start:self.end])
        weight_list = F.softmax(
                torch.sigmoid(learnable_weight(adopted_feat_list).view(self.end - self.start, -1).T), dim=1)
        weighted_feat = two_dim_weighted_add(
                feat_list[self.start:self.end], weight_list=weight_list)
        
        return weighted_feat
        
    def ori_attention(self, feat_list, learnable_weight):
        reference_feat = feat_list[0].repeat(self.end - self.start, 1)
        adopted_feat_list = torch.hstack(
                (reference_feat, torch.vstack(feat_list[self.start:self.end])))
        weight_list = F.softmax(
                torch.sigmoid(learnable_weight(adopted_feat_list).view(-1, self.end - self.start)), dim=1)
                
        weighted_feat = two_dim_weighted_add(
                feat_list[self.start:self.end], weight_list=weight_list)
        
        return weighted_feat
        
    def none_attention(self, feat_list, learnable_weight):
        weighted_feat = feat_list[0]
        for id,feat in enumerate(feat_list):
            if id>0:
                weighted_feat += feat_list[id]
        
        return weighted_feat

    def combine(self, original_feat_list, a_feat_list, at_feat_list, aa_feat_list, aat_feat_list, ata_feat_list, atat_feat_list):
        weight_list = None
        original_weighted_feat = original_feat_list[0]

        if self.use_attention=="simple":
            a_weighted_feat = self.simple_attention(a_feat_list, self.a_learnable_weight)
            at_weighted_feat = self.simple_attention(at_feat_list, self.at_learnable_weight)
            aa_weighted_feat = self.simple_attention(aa_feat_list, self.aa_learnable_weight)
            aat_weighted_feat = self.simple_attention(aat_feat_list, self.aat_learnable_weight)
            ata_weighted_feat = self.simple_attention(ata_feat_list, self.ata_learnable_weight)
            atat_weighted_feat = self.simple_attention(atat_feat_list, self.atat_learnable_weight)
            
        elif self.use_attention=="gate":
            a_weighted_feat = self.gate_attention(a_feat_list, self.a_learnable_weight)
            at_weighted_feat = self.gate_attention(at_feat_list, self.at_learnable_weight)
            aa_weighted_feat = self.gate_attention(aa_feat_list, self.aa_learnable_weight)
            aat_weighted_feat = self.gate_attention(aat_feat_list, self.aat_learnable_weight)
            ata_weighted_feat = self.gate_attention(ata_feat_list, self.ata_learnable_weight)
            atat_weighted_feat = self.gate_attention(atat_feat_list, self.atat_learnable_weight)
            
        elif self.use_attention=="ori_ref":
            a_weighted_feat = self.ori_attention(a_feat_list, self.a_learnable_weight)
            at_weighted_feat = self.ori_attention(at_feat_list, self.at_learnable_weight)
            aa_weighted_feat = self.ori_attention(aa_feat_list, self.aa_learnable_weight)
            aat_weighted_feat = self.ori_attention(aat_feat_list, self.aat_learnable_weight)
            ata_weighted_feat = self.ori_attention(ata_feat_list, self.ata_learnable_weight)
            atat_weighted_feat = self.ori_attention(atat_feat_list, self.atat_learnable_weight)
            
        elif self.use_attention=="original":
            a_weighted_feat = self.original_attention(a_feat_list, self.a_learnable_weight)
            at_weighted_feat = self.original_attention(at_feat_list, self.at_learnable_weight)
            aa_weighted_feat = self.original_attention(aa_feat_list, self.aa_learnable_weight)
            aat_weighted_feat = self.original_attention(aat_feat_list, self.aat_learnable_weight)
            ata_weighted_feat = self.original_attention(ata_feat_list, self.ata_learnable_weight)
            atat_weighted_feat = self.original_attention(atat_feat_list, self.atat_learnable_weight)
            
        else:
            a_weighted_feat = self.none_attention(a_feat_list, self.a_learnable_weight)
            at_weighted_feat = self.none_attention(at_feat_list, self.at_learnable_weight)
            aa_weighted_feat = self.none_attention(aa_feat_list, self.aa_learnable_weight)
            aat_weighted_feat = self.none_attention(aat_feat_list, self.aat_learnable_weight)
            ata_weighted_feat = self.none_attention(ata_feat_list, self.ata_learnable_weight)
            atat_weighted_feat = self.none_attention(atat_feat_list, self.atat_learnable_weight)
        
        return original_weighted_feat, a_weighted_feat, at_weighted_feat, aa_weighted_feat, aat_weighted_feat, ata_weighted_feat, atat_weighted_feat
   
    
    
    
    
class Args: #用来将字典转为变量的
    def __init__(self, **entries):
        self.__dict__.update(entries)
        
def calculate_gain(nonlinearity, param=None):
    linear_fns = ['linear', 'conv1d', 'conv2d', 'conv3d', 'conv_transpose1d', 'conv_transpose2d', 'conv_transpose3d']
    complex_linear_fns = ['c_linear', 'c_conv1d', 'c_conv2d', 'c_conv3d', 'c_conv_transpose1d', 'c_conv_transpose2d', 'c_conv_transpose3d']
    if nonlinearity in linear_fns or nonlinearity == 'sigmoid' or nonlinearity in complex_linear_fns or nonlinearity == 'c_sigmoid':
        return 1
    elif nonlinearity == 'tanh' or nonlinearity == 'c_tanh' or nonlinearity == 'mod_tanh':
        return 5.0 / 3
    elif nonlinearity == 'relu' or nonlinearity == 'c_relu' or nonlinearity == 'z_relu' or nonlinearity == 'mod_relu':
        return math.sqrt(2.0)
    elif nonlinearity == 'leaky_relu' or nonlinearity == 'c_leaky_relu':
        if param is None:
            negative_slope = 0.01
        elif not isinstance(param, bool) and isinstance(param, int) or isinstance(param, float):
            # True/False are instances of int, hence check above
            negative_slope = param
        else:
            raise ValueError("negative_slope {} not a valid number".format(param))
        return math.sqrt(2.0 / (1 + negative_slope ** 2))
    elif nonlinearity == 'selu' or nonlinearity == 'c_selu':
        # Value found empirically (https://github.com/pytorch/pytorch/pull/50664)
        return 3.0 / 4
    else:
        raise ValueError("Unsupported nonlinearity {}".format(nonlinearity))

def complex_xavier_uniform_(tensor: Tensor, gain: float = 1.) -> Tensor:
    if tensor.is_complex():
        fan_in, fan_out = init._calculate_fan_in_and_fan_out(tensor)
        sigma = gain / math.sqrt(float(fan_in + fan_out))
        magnitude = torch.from_numpy(np.random.rayleigh(scale=sigma, size=tensor.size()))
        with torch.no_grad():
            phase = tensor.real.uniform_(-math.pi, math.pi).type(tensor.type())
            phase.mul_(1j)
            phase.exp_()
            phase.mul_(magnitude)
            tensor.zero_()
            return tensor.add_(phase)
    else:
        return init.xavier_uniform_(tensor=tensor, gain=gain)

def complex_kaiming_uniform_(tensor: Tensor, a: float = 0., mode: str = 'fan_in', nonlinearity: str = 'leaky_relu'):
    if tensor.is_complex():
        fan = init._calculate_correct_fan(tensor, mode)
        gain = init.calculate_gain(nonlinearity, a)
        sigma = gain / math.sqrt(float(fan))
        magnitude = torch.from_numpy(np.random.rayleigh(scale=sigma, size=tensor.size()))
        with torch.no_grad():
            phase = tensor.real.uniform_(-math.pi, math.pi).type(tensor.type())
            phase.mul_(1j)
            phase.exp_()
            phase.mul_(magnitude)
            tensor.zero_()
            return tensor.add_(phase)
    else:
        return init.kaiming_uniform_(tensor=tensor, a=a, mode=mode, nonlinearity=nonlinearity)

def complex_xavier_normal_(tensor: Tensor, gain: float = 1.) -> Tensor:
    if tensor.is_complex():
        fan_in, fan_out = init._calculate_fan_in_and_fan_out(tensor)
        sigma = gain / math.sqrt(float(fan_in + fan_out))
        magnitude = torch.from_numpy(np.random.rayleigh(scale=sigma, size=tensor.size()))
        with torch.no_grad():
            phase = tensor.real.normal_(0, sigma).type(tensor.type())
            phase.mul_(1j)
            phase.exp_()
            phase.mul_(magnitude)
            tensor.zero_()
            return tensor.add_(phase)
    else:
        return init.xavier_normal_(tensor=tensor, gain=gain)

def complex_kaiming_normal_(tensor: Tensor, a: float = 0., mode: str = 'fan_in', nonlinearity: str = 'leaky_relu'):
    if tensor.is_complex():
        fan = init._calculate_correct_fan(tensor, mode)
        gain = init.calculate_gain(nonlinearity, a)
        sigma = gain / math.sqrt(float(fan))
        magnitude = torch.from_numpy(np.random.rayleigh(scale=sigma, size=tensor.size()))
        with torch.no_grad():
            phase = tensor.real.normal_(0, sigma).type(tensor.type())
            phase.mul_(1j)
            phase.exp_()
            phase.mul_(magnitude)
            tensor.zero_()
            return tensor.add_(phase)
    else:
        return init.kaiming_normal_(tensor=tensor, a=a, mode=mode, nonlinearity=nonlinearity)
    
def sparse_to_torch_sparse_tensor(sparse_matrix):
    """
    将 scipy.sparse 矩阵转换为 PyTorch 稀疏张量。
    """
    sparse_matrix = sparse_matrix.tocoo()  # 转换为 COO 格式
    indices = torch.from_numpy(
        np.vstack((sparse_matrix.row, sparse_matrix.col)).astype(np.int64)
    )
    values = torch.from_numpy(sparse_matrix.data)
    shape = torch.Size(sparse_matrix.shape)
    return torch.sparse_coo_tensor(indices, values, shape)

#fabernet
######################################################
def f_get_norm_adj(adj, norm , exponent = -0.25):
    if norm == "sym":
        return gcn_norm(adj, add_self_loops=False)
    elif norm == "dir_ones":
        return f_directed_norm_ones(adj)
    elif norm == "row":
        return f_row_norm(adj)
    elif norm == "col":
        return f_col_norm(adj)
    elif norm == "dir":
        return f_directed_norm(adj, exponent)
    elif norm == "norm_laplacian":
        return f_norm_laplacian(adj)
    elif norm == "opposite":
        return f_directed_opposite_norm(adj)
    else:
        raise ValueError(f"{norm} normalization is not supported")
    
def f_directed_norm_ones(adj):
    """
    Applies the normalization for directed graphs:
        \mathbf{D}_{out}^{-1/2} \mathbf{A} \mathbf{D}_{in}^{-1/2}.add_self_loops
    """
    in_deg = sparsesum(adj, dim=0)
    in_deg_inv_sqrt = in_deg.pow_(-0.5)
    in_deg_inv_sqrt.masked_fill_(in_deg_inv_sqrt == float("inf"), 1.0)

    out_deg = sparsesum(adj, dim=1)
    out_deg_inv_sqrt = out_deg.pow_(-0.5)
    out_deg_inv_sqrt.masked_fill_(out_deg_inv_sqrt == float("inf"), 1.0)

    adj = mul(adj, out_deg_inv_sqrt.view(-1, 1))
    adj = mul(adj, in_deg_inv_sqrt.view(1, -1))

    return adj

def f_row_norm(adj):
    """
    Applies the row-wise normalization:
        \mathbf{D}_{out}^{-1} \mathbf{A}
    """
    row_sum = sparsesum(adj, dim=1)
    scaled_inverted_row_sum = row_sum.pow_(-1)
    scaled_inverted_row_sum.masked_fill_(scaled_inverted_row_sum == float("inf"), 0.0)
    matrix = mul(adj, row_sum.view(-1, 1))

    return matrix

def f_col_norm(adj):
    """
    Applies the row-wise normalization:
        \mathbf{D}_{out}^{-1} \mathbf{A}
    """
    row_sum = sparsesum(adj, dim=0)
    scaled_inverted_col_sum = row_sum.pow_(-0.20)
    scaled_inverted_col_sum.masked_fill_(scaled_inverted_col_sum == float("inf"), 0.0)
    matrix = mul(adj, row_sum.view(1, -1))

    return matrix

def f_directed_norm(adj, exponent):
    """
    Applies the normalization for directed graphs:
        \mathbf{D}_{out}^{-1/2} \mathbf{A} \mathbf{D}_{in}^{-1/2}.
    """
    in_deg = sparsesum(adj, dim=0)
    in_deg_inv_sqrt = in_deg.pow_(exponent)
    in_deg_inv_sqrt.masked_fill_(in_deg_inv_sqrt == float("inf"), 0.0)

    out_deg = sparsesum(adj, dim=1)
    out_deg_inv_sqrt = out_deg.pow_(exponent)
    out_deg_inv_sqrt.masked_fill_(out_deg_inv_sqrt == float("inf"), 0.0)

    adj = mul(adj, out_deg_inv_sqrt.view(-1, 1))
    adj = mul(adj, in_deg_inv_sqrt.view(1, -1))

    
    return adj

def f_norm_laplacian(adj):
    
    in_deg = sparsesum(adj, dim=0)
    in_deg_inv_sqrt = in_deg.pow_(-0.5)*(-1)
    in_deg_inv_sqrt.masked_fill_(in_deg_inv_sqrt == float("-inf"), -1.0)

    out_deg = sparsesum(adj, dim=1)
    out_deg_inv_sqrt = out_deg.pow_(-0.5)*(-1)
    out_deg_inv_sqrt.masked_fill_(out_deg_inv_sqrt == float("-inf"), -1.0)

    adj = mul(adj, out_deg_inv_sqrt.view(-1, 1))
    adj = mul(adj, in_deg_inv_sqrt.view(1, -1))

    row, col = torch.arange(adj.size(0)), torch.arange(adj.size(0))
    identity_matrix = SparseTensor(row=row, col=col, sparse_sizes=(adj.size(0), adj.size(0))).to(device = adj.device())
    
    return adj.add(identity_matrix)

def f_directed_opposite_norm(adj):
    """
    Applies the normalization for directed graphs:
        \mathbf{D}_{out}^{-1/2} \mathbf{A} \mathbf{D}_{in}^{-1/2}.
    """
    in_deg = sparsesum(adj, dim=0)
    in_deg_inv_sqrt = in_deg.pow_(-0.5)
    in_deg_inv_sqrt.masked_fill_(in_deg_inv_sqrt == float("inf"), 1.0)

    out_deg = sparsesum(adj, dim=1)
    out_deg_inv_sqrt = out_deg.pow_(-0.5)
    out_deg_inv_sqrt.masked_fill_(out_deg_inv_sqrt == float("inf"), 1.0)

    adj = mul(adj, out_deg_inv_sqrt.view(1, -1))
    adj = mul(adj, in_deg_inv_sqrt.view(-1, 1))

    
    return adj
###################################################################




# A2DUG(pxy)
class MLP(torch.nn.Module):
    """ adapted from https://github.com/CUAI/CorrectAndSmooth/blob/master/gen_models.py """
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers,
                dropout=.5):
        super(MLP, self).__init__()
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

    def forward(self, data, input_tensor=False):
        if not input_tensor:
            x = data.graph['node_feat']
        else:
            x = data
        for i, lin in enumerate(self.lins[:-1]):
            x = lin(x)
            x = F.relu(x, inplace=True)
            x = self.bns[i](x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lins[-1](x)
        return x
    
    
    
# lightdic(pxy)
# Might include training parameters
class ComMessageOp(nn.Module):
    def __init__(self, start=None, end=None):
        super(ComMessageOp, self).__init__()
        self.aggr_type = None
        self.start, self.end = start, end

    def aggr_type(self):
        return self.aggr_type

    def combine(self, real_feat_list, imag_feat_list):
        return NotImplementedError

    def aggregate(self, real_feat_list, imag_feat_list):
        if not isinstance(real_feat_list, list) or not isinstance(imag_feat_list, list):
            return TypeError("The input must be a list consists of feature matrices!")
        for feat in real_feat_list:
            if not isinstance(feat, Tensor):
                raise TypeError("The real feature matrices must be tensors!")
        for feat in imag_feat_list:
            if not isinstance(feat, Tensor):
                raise TypeError("The imag feature matrices must be tensors!")
            
        return self.combine(real_feat_list, imag_feat_list)

class ComLastMessageOp(ComMessageOp):
    def __init__(self):
        super(ComLastMessageOp, self).__init__()
        self.aggr_type = "last"

    def combine(self, real_feat_list, imag_feat_list):
        return real_feat_list[-1], imag_feat_list[-1]

def adj_to_directed_symmetric_mag_norm(adj, r, q):
    num_nodes = adj.shape[0]
    row, col = torch.tensor(adj.row, dtype=torch.long), torch.tensor(adj.col, dtype=torch.long)         # r,c
    edge_weight = torch.tensor(adj.data)                                        # weight

    row, col = torch.cat([row, col], dim=0), torch.cat([col, row], dim=0)       # r+c, c+r
    edge_index = torch.stack([row, col], dim=0)                                 # r+c, c+r -> [A(u,v), A(v,u)]
    sym_attr = torch.cat([edge_weight, edge_weight], dim=0)                     # weight x [A(u,v), A(v,u)]
    theta_attr = torch.cat([edge_weight, -edge_weight], dim=0)                  # weight x [A(u,v)}, -A(v,u)]
    edge_attr = torch.stack([sym_attr, theta_attr], dim=1)                      # weight x {[A(u,v), A(v,u)], [A(v,u), -A(v,u)]}
    edge_index_sym, edge_attr = coalesce(edge_index, edge_attr,                 # edge_weight_sym -> edge_attr[:, 0]: weight x [A(u,v) + A(v,u)]
                                num_nodes,num_nodes, "add")                     # theta_weight -> edge_attr[:, 1]: weight x [A(u,v) - A(v,u)]
    edge_weight_sym = edge_attr[:, 0]                                           
    edge_weight_sym = edge_weight_sym/2                                         # edge_weight_sym = edge_weight_sym / 2 -> A_s(u,v)
    loop_weight_sym = torch.ones((num_nodes))
    edge_weight_sym = torch.hstack((edge_weight_sym, loop_weight_sym))          # edge_weight_sym = edge_weight_sym + self-loop -> \widetilde{A}_s(u,v)
    loop_edge_u_v = torch.linspace(0, num_nodes-1, steps=num_nodes, dtype=int)
    loop_edge_index_u = torch.hstack((edge_index_sym[0], loop_edge_u_v))
    loop_edge_index_v = torch.hstack((edge_index_sym[1], loop_edge_u_v))
    edge_index_sym = torch.vstack((loop_edge_index_u, loop_edge_index_v))       # edge_index_sym: \widetilde{A}_s(u,v) edge index

    theta_weight = edge_attr[:, 1]
    loop_weight = torch.zeros((num_nodes))
    theta_weight = torch.hstack((theta_weight, loop_weight))                    # theta_weight = theta_weight (no self-loops)

    row, col = edge_index_sym[0], edge_index_sym[1]  
    deg = scatter_add(edge_weight_sym, row, dim=0, dim_size=num_nodes)          # D_s(u,u)

    edge_weight_q = torch.exp(1j * 2 * np.pi * q * theta_weight)                # exp(i\theta^{q}) -> exp(i x 2\pi x q x  weight x [A(u,v) - A(v,u)])
    
    deg_inv_sqrt_left = torch.pow(deg, r-1)
    deg_inv_sqrt_left.masked_fill_(deg_inv_sqrt_left == float('inf'), 0)
    deg_inv_sqrt_right = torch.pow(deg, -r)
    deg_inv_sqrt_right.masked_fill_(deg_inv_sqrt_right == float('inf'), 0)
    edge_weight = deg_inv_sqrt_left[row] * edge_weight_sym * deg_inv_sqrt_right[col] * edge_weight_q


    edge_weight_real = edge_weight.real
    edge_weight_imag = edge_weight.imag

    real_adj_normalized = csr_matrix((edge_weight_real.numpy(), (row.numpy(), col.numpy())),shape=(num_nodes, num_nodes))
    imag_adj_normalized = csr_matrix((edge_weight_imag.numpy(), (row.numpy(), col.numpy())),shape=(num_nodes, num_nodes))

    return real_adj_normalized, imag_adj_normalized

class calculator:
    def __init__(self, value, r_step=0, i_step=0):
        self.value = value
        self.r_step = r_step
        self.i_step = i_step

    def prop_step(self):
        return self.r_step + self.i_step
    
    def reversal(self):
        if self.i_step & 1 == 0 and self.i_step != 0:
            self.value = -self.value
    
    def set_variable(self, value, r=False, i=False):
        self.value = value
        if r:   self.r_step += 1
        elif i: self.i_step += 1

def csr_sparse_dense_matmul(adj, feature):
    file_path = osp.abspath(__file__)
    dir_path = osp.split(file_path)[0]

    ctl_lib = ctl.load_library("./csrc/libmatmul.so", dir_path)

    arr_1d_int = ctl.ndpointer(
        dtype=np.int32,
        ndim=1,
        flags="CONTIGUOUS"
    )

    arr_1d_float = ctl.ndpointer(
        dtype=np.float32,
        ndim=1,
        flags="CONTIGUOUS"
    )
    ctl_lib.FloatCSRMulDenseOMP.argtypes = [arr_1d_float, arr_1d_float, arr_1d_int, arr_1d_int, arr_1d_float,
                                            c_int, c_int]
    ctl_lib.FloatCSRMulDenseOMP.restypes = None

    answer = np.zeros(feature.shape).astype(np.float32).flatten()
    data = adj.data.astype(np.float32)
    indices = adj.indices
    indptr = adj.indptr
    mat = feature.flatten().astype(np.float32)
    mat_row, mat_col = feature.shape

    ctl_lib.FloatCSRMulDenseOMP(answer, data, indices, indptr, mat, mat_row, mat_col)

    return answer.reshape(feature.shape)

def ada_platform_one_step_propagation(adj, x):
    if platform.system() == "Linux":
        one_step_prop_x = csr_sparse_dense_matmul(adj, x)
    else:
        one_step_prop_x = adj.dot(x)
    return one_step_prop_x

def calculate_real_imag_feat(tmp_prop_feat_calculator_out_list):
    real_feat_list = []
    imag_feat_list = []
        
    for k in range(len(tmp_prop_feat_calculator_out_list)):
        tmp_calculator = tmp_prop_feat_calculator_out_list[k]
        if tmp_calculator.i_step & 1 == 0 and tmp_calculator.i_step != 0:
            real_feat_list.append(tmp_calculator.value)
        elif tmp_calculator.i_step == 0:
            real_feat_list.append(tmp_calculator.value)
        else:
            imag_feat_list.append(tmp_calculator.value)

    if len(real_feat_list) != len(imag_feat_list):
        raise RuntimeError("Something wrong!")
    

    for k in range(len(real_feat_list)):
        if k == 0:
            real_feat = real_feat_list[k]
            imag_feat = imag_feat_list[k]
        else:
            real_feat += real_feat_list[k]
            imag_feat += imag_feat_list[k]
    return real_feat, imag_feat

class ComGraphOp:
    def __init__(self, model_name, data_name, prop_steps, r=None, q=None):
        self.data_name = data_name
        self.model_name = model_name
        self.prop_steps = prop_steps
        self.r = r 
        self.q = q
        self.real_adj = None
        self.imag_adj = None

    def construct_adj(self, adj):
        raise NotImplementedError

    def propagate(self, adj, feature):
        if not os.path.exists(f"./data_preprocess/{self.model_name}"):
            os.makedirs(f"./data_preprocess/{self.model_name}")
        real_saved = f'./data_preprocess/{self.model_name}/{self.data_name}_realfeat_{self.r}_{self.q}_{self.prop_steps}.pt'
        imag_saved = f'./data_preprocess/{self.model_name}/{self.data_name}_imagfeat_{self.r}_{self.q}_{self.prop_steps}.pt'

        try:
            propagate_real_feature, propagate_imag_feature = torch.load(real_saved), torch.load(imag_saved)

        except:
            self.real_adj, self.imag_adj = self.construct_adj(adj)

            if not isinstance(adj, sp.csr_matrix):
                raise TypeError("The adjacency matrix must be a scipy csr sparse matrix!")
            elif not isinstance(feature, np.ndarray):
                if isinstance(feature, Tensor):
                    feature = feature.numpy()
                else:
                    raise TypeError("The feature matrix must be a numpy.ndarray!")
            elif self.real_adj.shape[1] != feature.shape[0] or self.imag_adj.shape[1] != feature.shape[0]:
                raise ValueError("Dimension mismatch detected for the adjacency and the feature matrix!")

            init_real_calculator = calculator(feature)
            init_imag_calculator = calculator(feature)

            real_prop_feat_list = [init_real_calculator.value]
            imag_prop_feat_list = [init_imag_calculator.value]
            tmp_prop_feat_calculator_in_list = []
            tmp_prop_feat_calculator_out_list = []

            for steps in range(self.prop_steps):
                if steps == 0:
                    real_feat_temp_value = ada_platform_one_step_propagation(self.real_adj, real_prop_feat_list[-1])
                    init_real_calculator.set_variable(real_feat_temp_value, r=True)
                    tmp_prop_feat_calculator_in_list.append(init_real_calculator)
                    real_prop_feat_list.append(init_real_calculator.value)

                    imag_feat_temp_value = ada_platform_one_step_propagation(self.imag_adj, imag_prop_feat_list[-1])
                    init_imag_calculator.set_variable(imag_feat_temp_value, i=True)
                    tmp_prop_feat_calculator_in_list.append(init_imag_calculator)
                    imag_prop_feat_list.append(init_imag_calculator.value)

                
                else:
                    for k in range(len(tmp_prop_feat_calculator_in_list)):
                        tmp_calculator = tmp_prop_feat_calculator_in_list[k]
                        new_calculator = calculator(tmp_calculator.value, tmp_calculator.r_step, tmp_calculator.i_step)
                        tmp_value = ada_platform_one_step_propagation(self.real_adj, tmp_calculator.value)
                        new_calculator.set_variable(tmp_value, r=True)
                        tmp_prop_feat_calculator_out_list.append(new_calculator)

                    for k in range(len(tmp_prop_feat_calculator_in_list)):
                        tmp_calculator = tmp_prop_feat_calculator_in_list[k]
                        new_calculator = calculator(tmp_calculator.value, tmp_calculator.r_step, tmp_calculator.i_step)
                        tmp_value = ada_platform_one_step_propagation(self.imag_adj, tmp_calculator.value)
                        new_calculator.set_variable(tmp_value, i=True)
                        new_calculator.reversal()
                        tmp_prop_feat_calculator_out_list.append(new_calculator)

                    real_feat, imag_feat = calculate_real_imag_feat(tmp_prop_feat_calculator_out_list)
                    real_prop_feat_list.append(real_feat)
                    imag_prop_feat_list.append(imag_feat)
                    tmp_prop_feat_calculator_in_list = tmp_prop_feat_calculator_out_list
                    tmp_prop_feat_calculator_out_list = []
            
            propagate_real_feature = [torch.FloatTensor(feat) for feat in real_prop_feat_list]
            propagate_imag_feature = [torch.FloatTensor(feat) for feat in imag_prop_feat_list]
            torch.save(propagate_real_feature, real_saved)
            torch.save(propagate_imag_feature, imag_saved)
            
        return propagate_real_feature, propagate_imag_feature

class SymDirMagLaplacianGraphOp(ComGraphOp):
    def __init__(self, model_name, data_name, prop_steps, r=0.5, q=0.25):
        super(SymDirMagLaplacianGraphOp, self).__init__(model_name, data_name, prop_steps, r, q)
        self.r = r
        self.q = q

    def construct_adj(self, adj):
        adj = adj.tocoo()
        real_adj_normalized, imag_adj_normalized = adj_to_directed_symmetric_mag_norm(adj, self.r, self.q)
        return real_adj_normalized, imag_adj_normalized
    
    
def top_sort(edge_index, graph_size):

    node_ids = np.arange(graph_size, dtype=int)

    node_order = np.zeros(graph_size, dtype=int)
    unevaluated_nodes = np.ones(graph_size, dtype=bool)

    parent_nodes = edge_index[0]
    child_nodes = edge_index[1]

    n = 0
    while unevaluated_nodes.any():
        # Find which parent nodes have not been evaluated
        unevaluated_mask = unevaluated_nodes[parent_nodes]

        # Find the child nodes of unevaluated parents
        unready_children = child_nodes[unevaluated_mask]

        # Mark nodes that have not yet been evaluated
        # and which are not in the list of children with unevaluated parent nodes
        nodes_to_evaluate = unevaluated_nodes & ~np.isin(node_ids, unready_children)

        node_order[nodes_to_evaluate] = n
        unevaluated_nodes[nodes_to_evaluate] = False

        n += 1

    return torch.from_numpy(node_order).long()
def eigvec_normalizer(EigVecs, EigVals, normalization="L2", eps=1e-12):
    """
    Implement different eigenvector normalizations.
    """

    EigVals = EigVals.unsqueeze(0)

    if normalization == "L1":
        # L1 normalization: eigvec / sum(abs(eigvec))
        denom = EigVecs.norm(p=1, dim=0, keepdim=True)

    elif normalization == "L2":
        # L2 normalization: eigvec / sqrt(sum(eigvec^2))
        denom = EigVecs.norm(p=2, dim=0, keepdim=True)

    elif normalization == "abs-max":
        # AbsMax normalization: eigvec / max|eigvec|
        denom = torch.max(EigVecs.abs(), dim=0, keepdim=True).values

    elif normalization == "wavelength":
        # AbsMax normalization, followed by wavelength multiplication:
        # eigvec * pi / (2 * max|eigvec| * sqrt(eigval))
        denom = torch.max(EigVecs.abs(), dim=0, keepdim=True).values
        eigval_denom = torch.sqrt(EigVals)
        eigval_denom[EigVals < eps] = 1  # Problem with eigval = 0
        denom = denom * eigval_denom * 2 / np.pi

    elif normalization == "wavelength-asin":
        # AbsMax normalization, followed by arcsin and wavelength multiplication:
        # arcsin(eigvec / max|eigvec|)  /  sqrt(eigval)
        denom_temp = torch.max(EigVecs.abs(), dim=0, keepdim=True).values.clamp_min(eps).expand_as(EigVecs)
        EigVecs = torch.asin(EigVecs / denom_temp)
        eigval_denom = torch.sqrt(EigVals)
        eigval_denom[EigVals < eps] = 1  # Problem with eigval = 0
        denom = eigval_denom

    elif normalization == "wavelength-soft":
        # AbsSoftmax normalization, followed by wavelength multiplication:
        # eigvec / (softmax|eigvec| * sqrt(eigval))
        denom = (F.softmax(EigVecs.abs(), dim=0) * EigVecs.abs()).sum(dim=0, keepdim=True)
        eigval_denom = torch.sqrt(EigVals)
        eigval_denom[EigVals < eps] = 1  # Problem with eigval = 0
        denom = denom * eigval_denom

    else:
        raise ValueError(f"Unsupported normalization `{normalization}`")

    denom = denom.clamp_min(eps).expand_as(EigVecs)
    EigVecs = EigVecs / denom

    return EigVecs

def get_lap_decomp_stats(evals, evects, max_freqs, eigvec_norm='L2'):
    """Compute Laplacian eigen-decomposition-based PE stats of the given graph.

    Args:
        evals, evects: Precomputed eigen-decomposition
        max_freqs: Maximum number of top smallest frequencies / eigenvecs to use
        eigvec_norm: Normalization for the eigen vectors of the Laplacian
    Returns:
        Tensor (num_nodes, max_freqs, 1) eigenvalues repeated for each node
        Tensor (num_nodes, max_freqs) of eigenvector values per node
    """
    N = len(evals)  # Number of nodes, including disconnected nodes.

    # Keep up to the maximum desired number of frequencies.
    idx = evals.argsort()[:max_freqs]
    evals, evects = evals[idx], np.real(evects[:, idx])
    evals = torch.from_numpy(np.real(evals)).clamp_min(0)

    # Normalize and pad eigen vectors.
    evects = torch.from_numpy(evects).float()
    evects = eigvec_normalizer(evects, evals, normalization=eigvec_norm)
    if N < max_freqs:
        EigVecs = F.pad(evects, (0, max_freqs - N), value=float('nan'))
    else:
        EigVecs = evects

    # Pad and save eigenvalues.
    if N < max_freqs:
        EigVals = F.pad(evals, (0, max_freqs - N), value=float('nan')).unsqueeze(0)
    else:
        EigVals = evals.unsqueeze(0)
    EigVals = EigVals.repeat(N, 1).unsqueeze(2)

    return EigVals, EigVecs
    
def add_order_info(graph):
    ns = torch.LongTensor([i for i in range(graph.num_nodes)])
    layers = torch.stack([top_sort(graph.edge_index, graph.num_nodes), ns], dim=0)
    ei2 = torch.LongTensor([list(graph.edge_index[1]), list(graph.edge_index[0])])
    layers2 = torch.stack([top_sort(ei2, graph.num_nodes), ns], dim=0)

    graph_size = graph.num_nodes
    edge_index = graph.edge_index
    node_ids = np.arange(graph_size, dtype=int)
    node_order = np.zeros(graph_size, dtype=int)
    unevaluated_nodes = np.ones(graph_size, dtype=bool)

    parent_nodes = edge_index[0]
    child_nodes = edge_index[1]

    n = 0
    while unevaluated_nodes.any():
        # Find which parent nodes have not been evaluated
        unevaluated_mask = unevaluated_nodes[parent_nodes]

        # Find the child nodes of unevaluated parents
        unready_children = child_nodes[unevaluated_mask]

        # Mark nodes that have not yet been evaluated
        # and which are not in the list of children with unevaluated parent nodes
        nodes_to_evaluate = unevaluated_nodes & ~np.isin(node_ids, unready_children)

        node_order[nodes_to_evaluate] = n
        unevaluated_nodes[nodes_to_evaluate] = False

        n += 1

    pe = torch.from_numpy(node_order).long()
    graph.abs_pe = pe
    data_new = Data(x=graph.x, edge_index=graph.edge_index)
    
    DG = to_networkx(data_new)
    # Compute DAG transitive closures
    TC = nx.transitive_closure_dag(DG)
    data_new = from_networkx(TC)
    edge_index_dag = data_new.edge_index
    num_nodes = graph.num_nodes
    graph.dag_rr_edge_index = to_undirected(edge_index_dag)
    undir_edge_index = to_undirected(graph.edge_index)
    L = to_scipy_sparse_matrix(
        *get_laplacian(undir_edge_index, normalization=None,
                    num_nodes=graph.num_nodes)
    )
    evals, evects = np.linalg.eigh(L.toarray())
    _, graph.Eigvecs = get_lap_decomp_stats(
        evals=evals, evects=evects,
        max_freqs=8,
        eigvec_norm='L2')
    
    # Statistics
    # global neighborhood
    # neighborhood+=(edge_index_dag.shape[1]*2)/num_nodes
    # print(neighborhood)

    # DAG mask
    max_num_nodes = num_nodes  # 动态调整大小
    mask_rc = torch.tensor([]).new_zeros(max_num_nodes, max_num_nodes).bool()
    for index1 in range(num_nodes):
        ne_idx = edge_index_dag[0] == index1
        le_idx = ne_idx.nonzero(as_tuple=True)[0]
        lp_edge_index = edge_index_dag[1, le_idx]
        ne_idx_inverse = edge_index_dag[1] == index1
        le_idx_inverse = ne_idx_inverse.nonzero(as_tuple=True)[0]
        lp_edge_index_inverse = edge_index_dag[0, le_idx_inverse]

        mask_r = torch.tensor([]).new_zeros(max_num_nodes).bool()
        valid_indices = lp_edge_index[lp_edge_index < max_num_nodes]  # 边界检查
        mask_r[valid_indices] = True
        valid_indices_inverse = lp_edge_index_inverse[lp_edge_index_inverse < max_num_nodes]  # 边界检查
        mask_r[valid_indices_inverse] = True
        mask_rc[index1] = ~mask_r

    graph.mask_rc = mask_rc
    graph.__setattr__("bi_layer_index", torch.stack([layers, layers2], dim=0))
    return graph


#edGNN(xjq)
def compute_node_degrees(g):
    """
    Given a graph, compute the degree of each node
    :param g: DGL graph
    :return: node_degrees: a tensor with the degree of each node
             node_degrees_ids: a labeled version of node_degrees (usable for 1-hot encoding)
    """
    fc = lambda i: g.in_degrees(i).item()
    node_degrees = list(map(fc, range(g.number_of_nodes())))
    unique_deg = list(set(node_degrees))
    mapping = dict(zip(unique_deg, list(range(len(unique_deg)))))
    node_degree_ids = [mapping[deg] for deg in node_degrees]
    return torch.LongTensor(node_degrees), torch.LongTensor(node_degree_ids)

def reset(nn):
    def _reset(item):
        if hasattr(item, 'reset_parameters'):
            item.reset_parameters()

    if nn is not None:
        if hasattr(nn, 'children') and len(list(nn.children())) > 0:
            for item in nn.children():
                _reset(item)
        else:
            _reset(nn)


def init_weights(m):
    if isinstance(m, Linear):
        stdv = 1. / math.sqrt(m.weight.size(1))
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            m.bias.data.uniform_(-stdv, stdv)

def reset_graph_features(g):
    keys = [GNN_NODE_FEAT_IN_KEY, GNN_AGG_MSG_KEY, GNN_MSG_KEY, GNN_NODE_FEAT_OUT_KEY]
    for key in keys:
        if key in g.ndata:
            del g.ndata[key]
    if GNN_EDGE_FEAT_KEY in g.edata:
        del g.edata[GNN_EDGE_FEAT_KEY] 

GNN_MSG_KEY = 'm'
GNN_NODE_FEAT_IN_KEY = 'hn_in'
GNN_NODE_FEAT_OUT_KEY = 'hn_out'
GNN_EDGE_FEAT_KEY = 'he'
GNN_AGG_MSG_KEY = 'h_msg'
GNN_NODE_NORM = 'norm'
GNN_NODE_LABELS_KEY = 'hnl'
GNN_NODE_ATTS_KEY = 'hna'
GNN_EDGE_LABELS_KEY = 'hel'
GNN_EDGE_NORM = 'norm'

GRAPH_CLASSIFICATION = 'graph_classification'
NODE_CLASSIFICATION = 'node_classification'

AIFB = 'aifb'
MUTAG = 'mutag'
MUTAGENICITY = 'mutagenicity'
PTC_FM = 'ptc_fm'
PTC_FR = 'ptc_fr'
PTC_MM = 'ptc_mm'
PTC_MR = 'ptc_mr'

def ada_platform_one_step_propagation(adj, x):
    if platform.system() == "Linux":
        one_step_prop_x = csr_sparse_dense_matmul(adj, x)
    else:
        one_step_prop_x = adj.dot(x)
    return one_step_prop_x


def adj_to_un_in_out_dir_symmetric_norm(adj, r):
    num_nodes = adj.shape[0]
    edge_weight = torch.ones((len(adj.data),))
    edge_index = torch.vstack((torch.from_numpy(adj.row), torch.from_numpy(adj.col)))
    fill_value = 1
    edge_index, edge_weight = add_self_loops(
        edge_index, edge_weight, fill_value, num_nodes)
    row, col = edge_index
    deg = scatter_add(edge_weight, row, dim=0, dim_size=num_nodes)

    un_edge_weight = edge_weight
    un_deg_inv_sqrt_left = torch.pow(deg, r - 1)
    un_deg_inv_sqrt_left.masked_fill_(un_deg_inv_sqrt_left == float('inf'), 0)
    un_deg_inv_sqrt_right = torch.pow(deg, -r)
    un_deg_inv_sqrt_right.masked_fill_(un_deg_inv_sqrt_right == float('inf'), 0)
    un_edge_weight = un_deg_inv_sqrt_left[row] * un_edge_weight * un_deg_inv_sqrt_right[col]
    un_adj_normalized = csr_matrix((un_edge_weight.numpy(), (row.numpy(), col.numpy())), shape=(num_nodes, num_nodes))

    deg_inv = deg.pow(-1)
    deg_inv[deg_inv == float('inf')] = 0
    p = deg_inv[row] * edge_weight
    p_dense = csr_matrix((p.numpy(), (row.numpy(), col.numpy())), shape=(num_nodes, num_nodes))

    in_L = p_dense.transpose().dot(p_dense).tocoo()
    out_L = p_dense.dot(p_dense.transpose()).tocoo()

    # row normalization
    in_row = torch.tensor(in_L.row, dtype=torch.int64)
    in_col = torch.tensor(in_L.col, dtype=torch.int64)
    in_edge_weight = torch.tensor(in_L.data)
    in_deg = scatter_add(in_edge_weight, in_row, dim=0, dim_size=num_nodes)

    in_deg_inv_sqrt_left = torch.pow(in_deg, r - 1)
    in_deg_inv_sqrt_left.masked_fill_(in_deg_inv_sqrt_left == float('inf'), 0)
    in_deg_inv_sqrt_right = torch.pow(in_deg, -r)
    in_deg_inv_sqrt_right.masked_fill_(in_deg_inv_sqrt_right == float('inf'), 0)
    in_edge_weight = in_deg_inv_sqrt_left[in_row] * in_edge_weight * in_deg_inv_sqrt_right[in_col]

    # row normalization
    out_row = torch.tensor(out_L.row, dtype=torch.int64)
    out_col = torch.tensor(out_L.col, dtype=torch.int64)
    out_edge_weight = torch.tensor(out_L.data)
    out_deg = scatter_add(out_edge_weight, out_row, dim=0, dim_size=num_nodes)

    out_deg_inv_sqrt_left = torch.pow(out_deg, r - 1)
    out_deg_inv_sqrt_left.masked_fill_(out_deg_inv_sqrt_left == float('inf'), 0)
    out_deg_inv_sqrt_right = torch.pow(out_deg, -r)
    out_deg_inv_sqrt_right.masked_fill_(out_deg_inv_sqrt_right == float('inf'), 0)
    out_edge_weight = out_deg_inv_sqrt_left[out_row] * out_edge_weight * out_deg_inv_sqrt_right[out_col]

    in_adj_normalized = csr_matrix((in_edge_weight.numpy(), (in_row.numpy(), in_col.numpy())),
                                   shape=(num_nodes, num_nodes))
    out_adj_normalized = csr_matrix((out_edge_weight.numpy(), (out_row.numpy(), out_col.numpy())),
                                    shape=(num_nodes, num_nodes))

    return un_adj_normalized, in_adj_normalized, out_adj_normalized

def normalize(mx):
    """Symmetric normalization with self-loop"""
    mx = mx + sp.eye(mx.shape[0])  # 添加自环，避免孤立节点问题
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -0.5).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    return r_mat_inv.dot(mx).dot(r_mat_inv)


def indicator(mx):
    """Convert non-zero entries to 1 (i.e., structural adjacency, no weights)"""
    mx = mx.copy()
    mx.data[:] = 1
    return mx

def adj_to_multi_ordered_symmetric_norm(adj):
    """
    Generate higher-order adjacency matrices (up to order-3) and apply symmetric normalization.
    """
    adj_d_out_1 = adj
    adj_d_in_1 = adj.transpose()

    # Order 2
    adj_d_out_2 = indicator(adj_d_out_1.dot(adj_d_out_1))
    adj_d_in_2 = indicator(adj_d_in_1.dot(adj_d_in_1))

    # Order 3
    adj_d_out_3 = indicator(adj_d_out_2.dot(adj_d_out_1))
    adj_d_in_3 = indicator(adj_d_in_2.dot(adj_d_in_1))

    # Cross terms
    adj_c_out_1 = indicator(adj_d_out_1.dot(adj_d_in_1))
    adj_c_out_2 = indicator(adj_d_out_2.dot(adj_d_in_2))
    adj_c_out_3 = indicator(adj_d_out_3.dot(adj_d_in_3))
    adj_c_in_1 = indicator(adj_d_in_1.dot(adj_d_out_1))
    adj_c_in_2 = indicator(adj_d_in_2.dot(adj_d_out_2))
    adj_c_in_3 = indicator(adj_d_in_3.dot(adj_d_out_3))

    # Normalize all
    adj_norm_dict = {
        'a1_d_o_norm': normalize(adj_d_out_1),
        'a1_d_i_norm': normalize(adj_d_in_1),
        'a2_d_o_norm': normalize(adj_d_out_2),
        'a2_d_i_norm': normalize(adj_d_in_2),
        'a3_d_o_norm': normalize(adj_d_out_3),
        'a3_d_i_norm': normalize(adj_d_in_3),
        'a1_c_o_norm': normalize(adj_c_out_1),
        'a2_c_o_norm': normalize(adj_c_out_2),
        'a3_c_o_norm': normalize(adj_c_out_3),
        'a1_c_i_norm': normalize(adj_c_in_1),
        'a2_c_i_norm': normalize(adj_c_in_2),
        'a3_c_i_norm': normalize(adj_c_in_3),
    }

    return adj_norm_dict



# magnet
def citation_datasets(root="./data", alpha=0.1, data_split = 10):
    # path = os.path.join(save_path, dataset)
    #os.makedirs(path, exist_ok=True)
    #dataset_path = os.path.join(path, '{}.npz'.format(dataset))
    g = load_npz_dataset(root)
    adj, features, labels = g['A'], g['X'], g['z']
    
    coo = adj.tocoo()
    values = coo.data
    indices = np.vstack((coo.row, coo.col))
    indices = torch.from_numpy(indices).long()
    features = torch.from_numpy(features.todense()).float()

    # Set new random splits:
    # * 20 * num_classes labels for training
    # * 500 labels for validation
    # * the rest for testing
    masks = {}
    masks['train'], masks['val'], masks['test'] = [], [] , []
    for split in range(data_split):
        mask = train_test_split(labels, seed=split, train_examples_per_class=20, val_size=500, test_size=None)

        mask['train'] = torch.from_numpy(mask['train']).bool()
        mask['val'] = torch.from_numpy(mask['val']).bool()
        mask['test'] = torch.from_numpy(mask['test']).bool()
    
        masks['train'].append(mask['train'].unsqueeze(-1))
        masks['val'].append(mask['val'].unsqueeze(-1))
        masks['test'].append(mask['test'].unsqueeze(-1))

    labels = torch.from_numpy(labels).long()
    data = Data(x=features, edge_index=indices, edge_weight=None, y=labels)

    data.train_mask = torch.cat(masks['train'], axis=-1) 
    data.val_mask   = torch.cat(masks['val'], axis=-1)
    data.test_mask  = torch.cat(masks['test'], axis=-1)

    return [data]


def load_npz_dataset(file_name):
    """Load a graph from a Numpy binary file.

    Parameters
    ----------
    file_name : str
        Name of the file to load.

    Returns
    -------
    graph : dict
        Dictionary that contains:
            * 'A' : The adjacency matrix in sparse matrix format
            * 'X' : The attribute matrix in sparse matrix format
            * 'z' : The ground truth class labels
            * Further dictionaries mapping node, class and attribute IDs

    """
    if not file_name.endswith('.npz'):
        file_name += file_name.split('/')[-2]+'.npz'
    with np.load(file_name, allow_pickle=True) as loader:
        loader = dict(loader)
        edge_index = loader['adj_indices'].copy()
        A = sp.csr_matrix((loader['adj_data'], loader['adj_indices'],
                           loader['adj_indptr']), shape=loader['adj_shape'])

        X = sp.csr_matrix((loader['attr_data'], loader['attr_indices'],
                           loader['attr_indptr']), shape=loader['attr_shape'])

        z = loader.get('labels')

        graph = {
            'A': A,
            'X': X,
            'z': z
        }

        idx_to_node = loader.get('idx_to_node')
        if idx_to_node:
            idx_to_node = idx_to_node.tolist()
            graph['idx_to_node'] = idx_to_node

        idx_to_attr = loader.get('idx_to_attr')
        if idx_to_attr:
            idx_to_attr = idx_to_attr.tolist()
            graph['idx_to_attr'] = idx_to_attr

        idx_to_class = loader.get('idx_to_class')
        if idx_to_class:
            idx_to_class = idx_to_class.tolist()
            graph['idx_to_class'] = idx_to_class

        return graph
    

def train_test_split(labels, seed, train_examples_per_class=None, val_examples_per_class=None, test_examples_per_class=None, train_size=None, val_size=None, test_size=None):
    random_state = np.random.RandomState(seed)
    train_indices, val_indices, test_indices = get_train_val_test_split(
        random_state, labels, train_examples_per_class, val_examples_per_class, test_examples_per_class, train_size, val_size, test_size)

    #print('number of training: {}'.format(len(train_indices)))
    #print('number of validation: {}'.format(len(val_indices)))
    #print('number of testing: {}'.format(len(test_indices)))

    train_mask = np.zeros((labels.shape[0], 1), dtype=int)
    train_mask[train_indices, 0] = 1
    train_mask = np.squeeze(train_mask, 1)
    val_mask = np.zeros((labels.shape[0], 1), dtype=int)
    val_mask[val_indices, 0] = 1
    val_mask = np.squeeze(val_mask, 1)
    test_mask = np.zeros((labels.shape[0], 1), dtype=int)
    test_mask[test_indices, 0] = 1
    test_mask = np.squeeze(test_mask, 1)
    mask = {}
    mask['train'] = train_mask
    mask['val'] = val_mask
    mask['test'] = test_mask
    return mask

def get_train_val_test_split(random_state,
                             labels,
                             train_examples_per_class=None, val_examples_per_class=None,
                             test_examples_per_class=None,
                             train_size=None, val_size=None, test_size=None):
    num_samples = labels.shape[0]
    num_classes = labels.max()+1
    remaining_indices = list(range(num_samples))

    if train_examples_per_class is not None:
        train_indices = sample_per_class(
            random_state, labels, train_examples_per_class)
    else:
        # select train examples with no respect to class distribution
        train_indices = random_state.choice(
            remaining_indices, train_size, replace=False)

    if val_examples_per_class is not None:
        val_indices = sample_per_class(
            random_state, labels, val_examples_per_class, forbidden_indices=train_indices)
    else:
        remaining_indices = np.setdiff1d(remaining_indices, train_indices)
        val_indices = random_state.choice(
            remaining_indices, val_size, replace=False)

    forbidden_indices = np.concatenate((train_indices, val_indices))
    if test_examples_per_class is not None:
        test_indices = sample_per_class(random_state, labels, test_examples_per_class,
                                        forbidden_indices=forbidden_indices)
    elif test_size is not None:
        remaining_indices = np.setdiff1d(remaining_indices, forbidden_indices)
        test_indices = random_state.choice(
            remaining_indices, test_size, replace=False)
    else:
        test_indices = np.setdiff1d(remaining_indices, forbidden_indices)

    # assert that there are no duplicates in sets
    assert len(set(train_indices)) == len(train_indices)
    assert len(set(val_indices)) == len(val_indices)
    assert len(set(test_indices)) == len(test_indices)
    # assert sets are mutually exclusive
    assert len(set(train_indices) - set(val_indices)
               ) == len(set(train_indices))
    assert len(set(train_indices) - set(test_indices)
               ) == len(set(train_indices))
    assert len(set(val_indices) - set(test_indices)) == len(set(val_indices))
    if test_size is None and test_examples_per_class is None:
        # all indices must be part of the split
        assert len(np.concatenate(
            (train_indices, val_indices, test_indices))) == num_samples

    if train_examples_per_class is not None:
        train_labels = labels[train_indices]
        train_sum = np.sum(train_labels, axis=0)
        # assert all classes have equal cardinality
        assert np.unique(train_sum).size == 1

    if val_examples_per_class is not None:
        val_labels = labels[val_indices]
        val_sum = np.sum(val_labels, axis=0)
        # assert all classes have equal cardinality
        assert np.unique(val_sum).size == 1

    if test_examples_per_class is not None:
        test_labels = labels[test_indices]
        test_sum = np.sum(test_labels, axis=0)
        # assert all classes have equal cardinality
        assert np.unique(test_sum).size == 1

    return train_indices, val_indices, test_indices

def sample_per_class(random_state, labels, num_examples_per_class, forbidden_indices=None):
    num_samples = labels.shape[0]
    num_classes = labels.max()+1
    sample_indices_per_class = {index: [] for index in range(num_classes)}

    # get indices sorted by class
    for class_index in range(num_classes):
        for sample_index in range(num_samples):
            if labels[sample_index] == class_index:
                if forbidden_indices is None or sample_index not in forbidden_indices:
                    sample_indices_per_class[class_index].append(sample_index)

    # get specified number of indices for each class
    return np.concatenate(
        [random_state.choice(sample_indices_per_class[class_index], num_examples_per_class, replace=False)
         for class_index in range(len(sample_indices_per_class))
         ])

def load_syn(root, name = None):
    data = pk.load(open(root + '.pk', 'rb'))
    if os.path.isdir(root) == False:
        try:
            os.makedirs(root)
        except FileExistsError:
            print('Folder exists!')
    return [data]

# sparse version of function geometric_dataset() 
def geometric_dataset_sparse(q, K, root='../dataset/data/tmp/', dataset=WebKB, 
                        load_only = False, save_pk = True, laplacian = True, gcn_appr = False):
    dataset = dataset(root=root)

    size = dataset[0].y.size(-1)
    #adj = torch.zeros(size, size).data.numpy().astype('uint8')
    #adj[dataset[0].edge_index[0], dataset[0].edge_index[1]] = 1

    f_node, e_node = dataset[0].edge_index[0], dataset[0].edge_index[1]

    label = dataset[0].y.data.numpy().astype('int')
    X = dataset[0].x.data.numpy().astype('float32')
    train_mask = dataset[0].train_mask.data.numpy().astype('bool_')
    val_mask = dataset[0].val_mask.data.numpy().astype('bool_')
    test_mask = dataset[0].test_mask.data.numpy().astype('bool_')

    if load_only:
        return X, label, train_mask, val_mask, test_mask
    
    try:
        L = hermitian_decomp_sparse(f_node, e_node, size, q, norm=True, laplacian=laplacian, 
            max_eigen = 2.0, gcn_appr = gcn_appr, edge_weight = dataset[0].edge_weight)
    except AttributeError:
        L = hermitian_decomp_sparse(f_node, e_node, size, q, norm=True, laplacian=laplacian, 
            max_eigen = 2.0, gcn_appr = gcn_appr, edge_weight = None)

    multi_order_laplacian = cheb_poly_sparse(L, K)
    
    save_name = root+'/data'+str(q)+'_'+str(K)
    if laplacian == False:
        save_name += '_P'
    if save_pk:
        data = {}
        data['L'] = multi_order_laplacian
        pk.dump(data, open(save_name+'_sparse.pk', 'wb'), protocol=pk.HIGHEST_PROTOCOL)
    return X, label, train_mask, val_mask, test_mask, multi_order_laplacian

def hermitian_decomp_sparse(row, col, size, q = 0.25, norm = True, laplacian = True, max_eigen = 2, 
gcn_appr = False, edge_weight = None):
    if edge_weight is None:
        A = coo_matrix((np.ones(len(row)), (row, col)), shape=(size, size), dtype=np.float32)
    else:
        A = coo_matrix((edge_weight, (row, col)), shape=(size, size), dtype=np.float32)
    
    diag = coo_matrix( (np.ones(size), (np.arange(size), np.arange(size))), shape=(size, size), dtype=np.float32)
    if gcn_appr:
        A += diag

    A_sym = 0.5*(A + A.T) # symmetrized adjacency

    if norm:
        d = np.array(A_sym.sum(axis=0))[0] # out degree
        d[d == 0] = 1
        d = np.power(d, -0.5)
        D = coo_matrix((d, (np.arange(size), np.arange(size))), shape=(size, size), dtype=np.float32)
        A_sym = D.dot(A_sym).dot(D)

    if laplacian:
        Theta = 2*np.pi*q*1j*(A - A.T) # phase angle array
        Theta.data = np.exp(Theta.data)
        if norm:
            D = diag
        else:
            d = np.sum(A_sym, axis = 0) # diag of degree array
            D = coo_matrix((d, (np.arange(size), np.arange(size))), shape=(size, size), dtype=np.float32)
        L = D - Theta.multiply(A_sym) #element-wise

    if norm:
        L = (2.0/max_eigen)*L - diag

    return L

def cheb_poly_sparse(A, K):
    K += 1
    N = A.shape[0]  # [N, N]
    #multi_order_laplacian = np.zeros([K, N, N], dtype=np.complex64)  # [K, N, N]
    multi_order_laplacian = []
    multi_order_laplacian.append( coo_matrix( (np.ones(N), (np.arange(N), np.arange(N))), 
                                                    shape=(N, N), dtype=np.float32) )
    if K == 1:
        return multi_order_laplacian
    else:
        multi_order_laplacian.append(A)
        if K == 2:
            return multi_order_laplacian
        else:
            for k in range(2, K):
                multi_order_laplacian.append( 2.0 * A.dot(multi_order_laplacian[k-1]) - multi_order_laplacian[k-2] )

    return multi_order_laplacian