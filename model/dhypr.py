import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from model.utils import adj_to_multi_ordered_symmetric_norm, scipy_sparse_mat_to_torch_sparse_tensor
from model.utils import artanh, tanh


class Manifold(object):
    def __init__(self):
        super().__init__()
        self.eps = 1e-8

    def sqdist(self, p1, p2, c): raise NotImplementedError
    def egrad2rgrad(self, p, dp, c): raise NotImplementedError
    def proj(self, p, c): raise NotImplementedError
    def proj_tan(self, u, p, c): raise NotImplementedError
    def proj_tan0(self, u, c): raise NotImplementedError
    def expmap(self, u, p, c): raise NotImplementedError
    def logmap(self, p1, p2, c): raise NotImplementedError
    def expmap0(self, u, c): raise NotImplementedError
    def logmap0(self, p, c): raise NotImplementedError
    def mobius_add(self, x, y, c, dim=-1): raise NotImplementedError
    def mobius_matvec(self, m, x, c): raise NotImplementedError
    def init_weights(self, w, c, irange=1e-5): raise NotImplementedError
    def inner(self, p, c, u, v=None, keepdim=False): raise NotImplementedError
    def ptransp(self, x, y, u, c): raise NotImplementedError
    def ptransp0(self, x, u, c): raise NotImplementedError


class PoincareBall(Manifold):
    def __init__(self):
        super().__init__()
        self.name = 'PoincareBall'
        self.min_norm = 1e-15
        self.eps = {torch.float32: 4e-3, torch.float64: 1e-5}

    def _lambda_x(self, x, c):
        x_sqnorm = torch.sum(x.data.pow(2), dim=-1, keepdim=True)
        return 2 / (1. - c * x_sqnorm).clamp_min(self.min_norm)

    def expmap0(self, u, c):
        sqrt_c = c ** 0.5
        u_norm = torch.clamp_min(u.norm(dim=-1, p=2, keepdim=True), self.min_norm)
        return tanh(sqrt_c * u_norm) * u / (sqrt_c * u_norm)

    def logmap0(self, p, c):
        sqrt_c = c ** 0.5
        p_norm = p.norm(dim=-1, p=2, keepdim=True).clamp_min(self.min_norm)
        return (1. / sqrt_c) * artanh(sqrt_c * p_norm) * p / p_norm

    def proj(self, x, c):
        norm = x.norm(dim=-1, keepdim=True).clamp_min(self.min_norm)
        maxnorm = (1 - self.eps[x.dtype]) / (c ** 0.5)
        cond = norm > maxnorm
        return torch.where(cond, x / norm * maxnorm, x)

    def mobius_add(self, x, y, c, dim=-1):
        x2 = x.pow(2).sum(dim=dim, keepdim=True)
        y2 = y.pow(2).sum(dim=dim, keepdim=True)
        xy = (x * y).sum(dim=dim, keepdim=True)
        num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
        denom = 1 + 2 * c * xy + c ** 2 * x2 * y2
        return num / denom.clamp_min(self.min_norm)


class HyperbolicLayer(nn.Module):
    def __init__(self, manifold, in_dim, out_dim, dropout):
        super().__init__()
        self.manifold = manifold
        self.linear = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adj, c_in, c_out):
        c_in, c_out = c_in.to(x.device), c_out.to(x.device)
        x = self.manifold.expmap0(x, c_in)
        x = self.manifold.proj(x, c_in)
        x = self.linear(x)
        x = self.manifold.proj(x, c_in)
        x = self.manifold.logmap0(x, c_in)
        x = torch.spmm(adj, x)
        x = F.relu(x)
        x = self.manifold.expmap0(x, c_out)
        x = self.manifold.proj(x, c_out)
        return x


class D_HYPR(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, proximity=1, dropout=0.5):
        super().__init__()
        self.manifold = PoincareBall()
        self.proximity = proximity
        self.dropout = dropout

        self.adj_dict = None
        self.processed_feature = None

        self.c = nn.Parameter(torch.tensor([0.1]), requires_grad=True)
        self.c_min, self.c_max = 1e-5, 1.0

        self.layers = nn.ModuleDict()
        for p in range(1, proximity + 1):
            for t in ['d_i', 'd_o', 'c_i', 'c_o']:
                key = f'model{p}_{t}'
                self.layers[key] = HyperbolicLayer(self.manifold, input_dim, hidden_dim, dropout)

        self.cls = nn.Linear(hidden_dim * 4 * proximity, output_dim)
        nn.init.xavier_uniform_(self.cls.weight)

        self.link_predictor = nn.Bilinear(hidden_dim * 4 * proximity, hidden_dim * 4 * proximity, 1)

    def preprocess(self, adj, feature):
        self.adj_dict = adj_to_multi_ordered_symmetric_norm(adj)
        for k in self.adj_dict:
            self.adj_dict[k] = scipy_sparse_mat_to_torch_sparse_tensor(self.adj_dict[k])
        self.processed_feature = torch.FloatTensor(feature)

    def forward(self, x, edge_index=None):
        if self.adj_dict is None:
            raise ValueError("Call preprocess before forward.")

        device = x.device
        self.c.data.clamp_(self.c_min, self.c_max)

        embeddings = []
        for p in range(1, self.proximity + 1):
            for t in ['d_i', 'd_o', 'c_i', 'c_o']:
                layer = self.layers[f'model{p}_{t}']
                adj = self.adj_dict[f'a{p}_{t}_norm'].to(device)
                out = layer(x, adj, self.c, self.c)
                embeddings.append(F.normalize(out, p=2, dim=-1))

        h = torch.cat(embeddings, dim=-1)
        h = F.dropout(h, p=self.dropout, training=self.training)

        # 链路预测模式：需要 edge_index
        if edge_index is not None and edge_index.dim() == 2 and edge_index.shape[0] == 2:
            src, dst = edge_index
            h_src, h_dst = h[src], h[dst]
            logits = self.link_predictor(h_src, h_dst).squeeze(-1)
            return logits

        # 节点分类模式：返回原始 logits（未 softmax）
        return self.cls(h)
