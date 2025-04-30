import torch
import torch.nn as nn
import torch.nn.functional as F
import scipy.sparse as sp
import numpy as np


def normalize_adj(adj, r=0.5):
    """计算对称归一化的 un/in/out 三个邻接矩阵"""
    adj = adj.tocoo()
    N = adj.shape[0]
    
    # 原始邻接矩阵
    adj_un = adj + adj.T
    adj_in = adj.T
    adj_out = adj

    def sym_norm(a):
        row_sum = np.array(a.sum(1)).flatten()
        d_inv_sqrt = np.power(row_sum + 1e-10, -r)
        d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
        return d_mat_inv_sqrt @ a @ d_mat_inv_sqrt

    return sym_norm(adj_un), sym_norm(adj_in), sym_norm(adj_out)


def spmm_numpy(adj: sp.csr_matrix, feat: torch.Tensor):
    # 注意 feat 必须先放到 CPU 才能和 scipy 稀疏矩阵相乘
    feat_cpu = feat.detach().cpu().numpy()
    out = adj.dot(feat_cpu)
    return torch.FloatTensor(out).to(feat.device)


class DGCN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.5, r=0.5):
        super(DGCN, self).__init__()
        self.r = r
        self.dropout = dropout
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        self.linear = nn.Linear(input_dim, hidden_dim)
        self.out_proj = nn.Linear(3 * hidden_dim, output_dim)

    def forward(self, x: torch.Tensor, adj: sp.csr_matrix):
        # 归一化 un/in/out 拉普拉斯
        adj_un, adj_in, adj_out = normalize_adj(adj, r=self.r)

        # 线性变换后进行有向三路传播
        x = self.linear(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x_un = spmm_numpy(adj_un, x)
        x_in = spmm_numpy(adj_in, x)
        x_out = spmm_numpy(adj_out, x)

        x_all = torch.cat([x_un, x_in, x_out], dim=-1)
        x_out = self.out_proj(x_all)

        return F.log_softmax(x_out, dim=1)
