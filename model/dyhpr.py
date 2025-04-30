import os
import torch.nn as nn
import torch
import math
import numpy as np
import scipy.sparse as sp
import torch.nn.init as init
import torch.nn.functional as F
from torch.nn import Parameter

from model.utils import artanh, get_dim_act_curv, normalize, sparse_mx_to_torch_sparse_tensor, tanh


class Linear(nn.Module):
    def __init__(self, in_features, out_features, dropout, act, use_bias):
        super(Linear, self).__init__()
        self.dropout = dropout
        self.linear = nn.Linear(in_features, out_features, use_bias)
        self.act = act

    def forward(self, x):
        hidden = self.linear.forward(x)
        hidden = F.dropout(hidden, self.dropout, training=self.training)
        out = self.act(hidden)
        return out


class FermiDiracDecoder(nn.Module):
    def __init__(self, r, t):
        super(FermiDiracDecoder, self).__init__()
        self.r = r
        self.t = t

    def forward(self, dist):
        probs = 1. / (torch.exp((dist - self.r) / self.t) + 1.0)
        return probs


class GravityDecoder(nn.Module):
    def __init__(self, manifold, in_features, out_features, c, act, use_bias, beta, lamb):
        super(GravityDecoder, self).__init__()
        self.manifold = manifold
        self.c = c
        
        self.linear = nn.Linear(in_features, out_features, use_bias)
        self.act = act
        
        self.eps = {torch.float32: 1e-7, torch.float64: 1e-15}
        self.beta = beta
        self.lamb = lamb

    def forward(self, x, idx, dist):
        
        x = self.manifold.proj_tan0(self.manifold.logmap0(x, c=self.c), c=self.c)
        
        h = self.linear.forward(x)   
        mass = self.act(h) 
        
        probs = torch.sigmoid(
            self.beta * (
                mass[idx[:, 1]].view(mass[idx[:, 1]].shape[0])
            ) - self.lamb * (
                torch.log(dist + self.eps[x.dtype])))
        # add eps to avoid nan in probs

        return probs, mass
    
class Decoder(nn.Module):
    def __init__(self, c):
        super(Decoder, self).__init__()
        self.c = c

    def decode(self, x, adj):
        if self.decode_adj:
            input = (x, adj)
            probs, _ = self.cls.forward(input)
        else:
            probs = self.cls.forward(x)
        return probs


class LinearDecoder(Decoder):
    def __init__(self, c, args):
        super(LinearDecoder, self).__init__(c)
        self.manifold = PoincareBall()
        self.input_dim = args.dim
        self.output_dim = args.n_classes
        self.bias = args.bias
        self.cls = Linear(self.input_dim, self.output_dim, args.dropout, lambda x: x, self.bias)
        self.decode_adj = False

    def decode(self, x, adj):
        h = self.manifold.proj_tan0(self.manifold.logmap0(x, c=self.c), c=self.c)
        return super(LinearDecoder, self).decode(h, adj)

    def extra_repr(self):
        return 'in_features={}, out_features={}, bias={}, c={}'.format(
                self.input_dim, self.output_dim, self.bias, self.c
        )
    
    
class SPDecoder(nn.Module):
    def __init__(self, c, args):
        super(SPDecoder, self).__init__()
        self.c = c
        self.manifold = PoincareBall()
        self.input_dim = 2*args.dim
        self.output_dim = args.n_classes
        self.bias = args.bias
        self.cls = Linear(self.input_dim, self.output_dim, args.dropout, lambda x: x, self.bias)

    def forward(self, x, idx):
        h = self.manifold.proj_tan0(self.manifold.logmap0(x, c=self.c), c=self.c)
        edge_feat = torch.cat([h[idx[:, 0], :], h[idx[:, 1], :]], dim=1)
        probs = self.cls.forward(edge_feat)

        return probs

    def extra_repr(self):
        return 'in_features={}, out_features={}, bias={}, c={}'.format(
                self.input_dim, self.output_dim, self.bias, self.c
        )
    
    

class DenseAtt(nn.Module):
    def __init__(self, in_features, dropout, act):
        super(DenseAtt, self).__init__()
        self.linear = nn.Linear(2 * in_features, 1, bias=True)
        self.act = act
        self.in_features = in_features

    def forward (self, x, adj):
        n = x.size(0)
        # n x 1 x d
        x_left = torch.unsqueeze(x, 1)
        x_left = x_left.expand(-1, n, -1)
        # 1 x n x d
        x_right = torch.unsqueeze(x, 0)
        x_right = x_right.expand(n, -1, -1)

        x_cat = torch.cat((x_left, x_right), dim=2)
        att_adj = self.linear(x_cat).squeeze()
        # att_adj = F.sigmoid(att_adj)
        att_adj = F.softmax(att_adj, dim=1)
        att_adj = torch.mul(adj.to_dense(), att_adj)
        return att_adj


class SpecialSpmmFunction(torch.autograd.Function):
    
    @staticmethod
    def forward(ctx, indices, values, shape, b):
        assert indices.requires_grad == False
        a = torch.sparse_coo_tensor(indices, values, shape)
        ctx.save_for_backward(a, b)
        ctx.N = shape[0]
        return torch.matmul(a, b)

    @staticmethod
    def backward(ctx, grad_output):
        a, b = ctx.saved_tensors
        grad_values = grad_b = None
        if ctx.needs_input_grad[1]:
            grad_a_dense = grad_output.matmul(b.t())
            edge_idx = a._indices()[0, :] * ctx.N + a._indices()[1, :]
            grad_values = grad_a_dense.view(-1)[edge_idx]
        if ctx.needs_input_grad[3]:
            grad_b = a.t().matmul(grad_output)
        return None, grad_values, None, grad_b


class SpecialSpmm(nn.Module):
    def forward(self, indices, values, shape, b):
        return SpecialSpmmFunction.apply(indices, values, shape, b)


class SpAttn(nn.Module):
    def __init__(self, in_features, out_features, dropout, alpha, activation):
        super(SpAttn, self).__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.alpha = alpha

        self.W = nn.Parameter(torch.zeros(size=(in_features, out_features)))
        nn.init.xavier_normal_(self.W.data, gain=1.414)

        self.a = nn.Parameter(torch.zeros(size=(1, 2 * out_features)))
        nn.init.xavier_normal_(self.a.data, gain=1.414)

        self.leakyrelu = nn.LeakyReLU(self.alpha)
        self.special_spmm = SpecialSpmm()
        self.act = activation

        
    def forward(self, input, adj, return_attn=False):
        N = input.size()[0]
        edge = adj._indices()

        h = torch.mm(input, self.W)
        # h: N x out
        assert not torch.isnan(h).any()

        # Self-attention on the nodes - Shared attention mechanism
        edge_h = torch.cat((h[edge[0, :], :], h[edge[1, :], :]), dim=1).t()
        # edge: 2*d x E

        edge_e = torch.exp(-self.leakyrelu(self.a.mm(edge_h).squeeze()))
        assert not torch.isnan(edge_e).any()
        # edge_e: E
        
        ones = torch.ones(size=(N, 1))
        if h.is_cuda:
            ones = ones.cuda()
        e_rowsum = self.special_spmm(edge, edge_e, torch.Size([N, N]), ones)
        # e_rowsum: N x 1
        
        if return_attn:
            # detach 
            attn_weights = [edge.cpu().detach().numpy(), 
                            edge_e.cpu().detach().numpy(), 
                            e_rowsum.cpu().detach().numpy()]
            
        h_prime = self.special_spmm(edge, edge_e, torch.Size([N, N]), h)
        assert not torch.isnan(h_prime).any()
        # h_prime: N x out
        h_prime = h_prime.div(e_rowsum)
        # h_prime: N x out
        assert not torch.isnan(h_prime).any()
        
        if return_attn:
            return self.act(h_prime), attn_weights
        else:
            return self.act(h_prime)

    def __repr__(self):
        return self.__class__.__name__ + ' (' + str(
            self.in_features) + ' -> ' + str(self.out_features) + ')'



class HyperbolicGraphConvolution(nn.Module):
    def __init__(self, manifold, in_features, out_features, c_in, c_out, dropout, act, use_bias):
        super(HyperbolicGraphConvolution, self).__init__()
        self.linear = HypLinear(manifold, in_features, out_features, c_in, dropout, use_bias)
        self.agg = HypAgg(manifold, c_in, out_features, dropout)
        self.hyp_act = HypAct(manifold, c_in, c_out, act)

    def forward(self, input):
        x, adj = input
        h = self.linear.forward(x)   
        h = self.agg.forward(h, adj)  
        h = self.hyp_act.forward(h)  
        return h
    

class HypLinear(nn.Module):
    def __init__(self, manifold, in_features, out_features, c, dropout, use_bias):
        super(HypLinear, self).__init__()
        self.manifold = manifold
        self.in_features = in_features
        self.out_features = out_features
        self.c = c
        self.dropout = dropout
        self.use_bias = use_bias
        self.bias = nn.Parameter(torch.Tensor(out_features))
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.reset_parameters()

    def reset_parameters(self):
        init.xavier_uniform_(self.weight, gain=math.sqrt(2))
        init.constant_(self.bias, 0)

    def forward(self, x):
        drop_weight = F.dropout(self.weight, self.dropout, training=self.training)
        mv = self.manifold.mobius_matvec(drop_weight, x, self.c)
        res = self.manifold.proj(mv, self.c)
        if self.use_bias: 
            bias = self.manifold.proj_tan0(self.bias.view(1, -1), self.c)
            hyp_bias = self.manifold.expmap0(bias, self.c)
            hyp_bias = self.manifold.proj(hyp_bias, self.c)
            res = self.manifold.mobius_add(res, hyp_bias, c=self.c)
            res = self.manifold.proj(res, self.c)
        return res
        
    def extra_repr(self):
        return 'in_features={}, out_features={}, c={}'.format(
                self.in_features, self.out_features, self.c
        )


class HypAttnAgg(nn.Module):
    def __init__(self, manifold, c, in_features, dropout, alpha, use_att, n_heads):
        super(HypAttnAgg, self).__init__()
        self.manifold = manifold
        self.c = c

        self.in_features = in_features
        self.dropout = dropout
        self.use_att = use_att
        
        self.nheads = n_heads
        
        if self.use_att:
            if self.nheads > 1:
                assert in_features % self.nheads == 0
                self.att = [SpAttn(
                    in_features, in_features//self.nheads, 
                    dropout, alpha, F.elu) for _ in range(self.nheads)]
                for i, attention in enumerate(self.att):
                    self.add_module('attention_{}'.format(i), attention)
            
            else:
                self.att = SpAttn(in_features, in_features, dropout, alpha, F.elu)
            
    def forward(self, x, adj):
        x_tangent = self.manifold.logmap0(x, c=self.c)
        if self.use_att:
            if self.nheads > 1:
                support_t_heads = []
                adj_att_heads = []
                for att in self.att:
                    support_t, adj_att = att(x_tangent, adj, return_attn=True)
                    support_t_heads.append(support_t)
                    adj_att_heads.append(adj_att)
                    
                support_t = torch.cat(support_t_heads, dim=1)
            else:
                support_t, adj_att = self.att(x_tangent, adj, return_attn=True)
        else:
            support_t = torch.spmm(adj, x_tangent)
            
        output = self.manifold.proj(self.manifold.expmap0(support_t, c=self.c), c=self.c)
        
        if self.use_att:
            if self.nheads > 1:
                return output, adj_att_heads
            else:
                return output, adj_att
        else:
            return output


    def extra_repr(self):
        return 'c={}'.format(self.c)


class HypAgg(nn.Module):
    def __init__(self, manifold, c, in_features, dropout):
        super(HypAgg, self).__init__()
        self.manifold = manifold
        self.c = c

        self.in_features = in_features
        self.dropout = dropout

    def forward(self, x, adj):
        x_tangent = self.manifold.logmap0(x, c=self.c)   
        support_t = torch.spmm(adj, x_tangent)  
        output = self.manifold.proj(self.manifold.expmap0(support_t, c=self.c), c=self.c)   
        return output

    def extra_repr(self):
        return 'c={}'.format(self.c)
    

class HypAct(nn.Module):
    def __init__(self, manifold, c_in, c_out, act):
        super(HypAct, self).__init__()
        self.manifold = manifold
        self.c_in = c_in
        self.c_out = c_out
        self.act = act

    def forward(self, x): 
        xt = self.act(self.manifold.logmap0(x, c=self.c_in))
        xt = self.manifold.proj_tan0(xt, c=self.c_out)
        return self.manifold.proj(self.manifold.expmap0(xt, c=self.c_out), c=self.c_out)

    def extra_repr(self):
        return 'c_in={}, c_out={}'.format(
                self.c_in, self.c_out
        )



class DHYPR(nn.Module):
    def __init__(self, c, args):
        super(DHYPR, self).__init__()
        self.args = args
        
        # self.manifold = getattr(manifolds, args.manifold)()
        self.manifold = PoincareBall()
        self.c = c
        
        assert args.num_layers > 1
        self.dims, self.acts, self.curvatures = get_dim_act_curv(args)
        self.curvatures.append(c)  
        
        if args.proximity == 1:
            self.model1_d_i = DHYPRLayer(args, self.manifold, self.dims, self.acts, self.curvatures)
            self.model1_d_o = DHYPRLayer(args, self.manifold, self.dims, self.acts, self.curvatures)
            self.model1_n_i = DHYPRLayer(args, self.manifold, self.dims, self.acts, self.curvatures)
            self.model1_n_o = DHYPRLayer(args, self.manifold, self.dims, self.acts, self.curvatures)
        elif args.proximity == 2:
            self.model1_d_i = DHYPRLayer(args, self.manifold, self.dims, self.acts, self.curvatures)
            self.model1_d_o = DHYPRLayer(args, self.manifold, self.dims, self.acts, self.curvatures)
            self.model1_n_i = DHYPRLayer(args, self.manifold, self.dims, self.acts, self.curvatures)
            self.model1_n_o = DHYPRLayer(args, self.manifold, self.dims, self.acts, self.curvatures)
            self.model2_d_i = DHYPRLayer(args, self.manifold, self.dims, self.acts, self.curvatures)
            self.model2_d_o = DHYPRLayer(args, self.manifold, self.dims, self.acts, self.curvatures)
            self.model2_n_i = DHYPRLayer(args, self.manifold, self.dims, self.acts, self.curvatures)
            self.model2_n_o = DHYPRLayer(args, self.manifold, self.dims, self.acts, self.curvatures)
        elif args.proximity == 3:
            self.model1_d_i = DHYPRLayer(args, self.manifold, self.dims, self.acts, self.curvatures)
            self.model1_d_o = DHYPRLayer(args, self.manifold, self.dims, self.acts, self.curvatures)
            self.model1_n_i = DHYPRLayer(args, self.manifold, self.dims, self.acts, self.curvatures)
            self.model1_n_o = DHYPRLayer(args, self.manifold, self.dims, self.acts, self.curvatures)
            self.model2_d_i = DHYPRLayer(args, self.manifold, self.dims, self.acts, self.curvatures)
            self.model2_d_o = DHYPRLayer(args, self.manifold, self.dims, self.acts, self.curvatures)
            self.model2_n_i = DHYPRLayer(args, self.manifold, self.dims, self.acts, self.curvatures)
            self.model2_n_o = DHYPRLayer(args, self.manifold, self.dims, self.acts, self.curvatures)
            self.model3_d_i = DHYPRLayer(args, self.manifold, self.dims, self.acts, self.curvatures)
            self.model3_d_o = DHYPRLayer(args, self.manifold, self.dims, self.acts, self.curvatures)
            self.model3_n_i = DHYPRLayer(args, self.manifold, self.dims, self.acts, self.curvatures)
            self.model3_n_o = DHYPRLayer(args, self.manifold, self.dims, self.acts, self.curvatures)
        else:
            os._exit(0)
        
        self.embed_agg = HypAttnAgg(self.manifold, c, self.dims[-1], args.dropout, 
                                               args.alpha, args.use_att, args.n_heads)
        
        self.proximity = args.proximity
        self.nnodes = args.n_nodes
        self.nrepre = args.proximity*4+1
        self.embed_agg_adj_size = args.n_nodes * self.nrepre
        
        embed_agg_adj = np.zeros((self.embed_agg_adj_size, self.embed_agg_adj_size))
        for n in range(self.nnodes):
            block_start = n*self.nrepre
            embed_agg_adj[block_start][block_start+1: block_start+self.nrepre] = 1

        embed_agg_adj = sp.csr_matrix(embed_agg_adj)
        self.embed_agg_adj = sparse_mx_to_torch_sparse_tensor(
            normalize(embed_agg_adj + sp.eye(embed_agg_adj.shape[0]))).to(args.device)
    
        
    def forward(self, x, adj):
        if self.proximity == 1:
            x1_d_is = self.model1_d_i.encode(x, adj['a1_d_i_norm'])
            x1_d_os = self.model1_d_o.encode(x, adj['a1_d_o_norm'])
            x1_n_is = self.model1_n_i.encode(x, adj['a1_n_i_norm'])
            x1_n_os = self.model1_n_o.encode(x, adj['a1_n_o_norm'])
        
            x1_d_i = x1_d_is[-1]
            x1_d_o = x1_d_os[-1]
            x1_n_i = x1_n_is[-1]
            x1_n_o = x1_n_os[-1]
           
            ### target embedding
            target_context = torch.stack((x1_d_i, x1_d_o, x1_n_i, x1_n_o))
            x1_d_i_w = self.manifold.mobius_mulscaler(1.0/8, x1_d_i, self.c)
            x1_d_o_w = self.manifold.mobius_mulscaler(1.0/8, x1_d_o, self.c)
            x1_n_i_w = self.manifold.mobius_mulscaler(1.0/8, x1_n_i, self.c)
            x1_n_o_w = self.manifold.mobius_mulscaler(1.0/8, x1_n_o, self.c)
            
            target = self.manifold.mobius_add(
                self.manifold.mobius_add(
                    self.manifold.mobius_add(x1_d_i_w, x1_d_o_w, self.c), 
                    x1_n_i_w, self.c), 
                x1_n_o_w, self.c)

            target_context_feat = torch.cat((target_context, target.unsqueeze(0)), dim=0).permute(1, 0, 2)
            target_context_feat = target_context_feat.reshape(self.nnodes*self.nrepre, self.dims[-1])

            if self.args.use_att:
                output, output_attn = self.embed_agg.forward(target_context_feat, self.embed_agg_adj)
                output = output.reshape(
                    self.nnodes, self.nrepre, self.dims[-1])[:, 0, :]

                embeddings = [x1_d_is, x1_d_os, x1_n_is, x1_n_os, output]

                return embeddings, output_attn
            else:
                output = self.embed_agg.forward(target_context_feat, self.embed_agg_adj).reshape(
                    self.nnodes, self.nrepre, self.dims[-1])[:, 0, :]

                embeddings = [x1_d_is, x1_d_os, x1_n_is, x1_n_os, output]

                return embeddings
            
        elif self.proximity == 2:
            x1_d_is = self.model1_d_i.encode(x, adj['a1_d_i_norm'])
            x1_d_os = self.model1_d_o.encode(x, adj['a1_d_o_norm'])
            x1_n_is = self.model1_n_i.encode(x, adj['a1_n_i_norm'])
            x1_n_os = self.model1_n_o.encode(x, adj['a1_n_o_norm'])
            x2_d_is = self.model2_d_i.encode(x, adj['a2_d_i_norm'])
            x2_d_os = self.model2_d_o.encode(x, adj['a2_d_o_norm'])
            x2_n_is = self.model2_n_i.encode(x, adj['a2_n_i_norm'])
            x2_n_os = self.model2_n_o.encode(x, adj['a2_n_o_norm'])

            x1_d_i = x1_d_is[-1]
            x1_d_o = x1_d_os[-1]
            x1_n_i = x1_n_is[-1]
            x1_n_o = x1_n_os[-1]
            x2_d_i = x2_d_is[-1]
            x2_d_o = x2_d_os[-1]
            x2_n_i = x2_n_is[-1]
            x2_n_o = x2_n_os[-1]

            ### target embedding
            target_context = torch.stack((x1_d_i, x1_d_o, x1_n_i, x1_n_o, x2_d_i, x2_d_o, x2_n_i, x2_n_o))
            x1_d_i_w = self.manifold.mobius_mulscaler(1.0/8, x1_d_i, self.c)
            x1_d_o_w = self.manifold.mobius_mulscaler(1.0/8, x1_d_o, self.c)
            x1_n_i_w = self.manifold.mobius_mulscaler(1.0/8, x1_n_i, self.c)
            x1_n_o_w = self.manifold.mobius_mulscaler(1.0/8, x1_n_o, self.c)
            x2_d_i_w = self.manifold.mobius_mulscaler(1.0/8, x2_d_i, self.c)
            x2_d_o_w = self.manifold.mobius_mulscaler(1.0/8, x2_d_o, self.c)
            x2_n_i_w = self.manifold.mobius_mulscaler(1.0/8, x2_n_i, self.c)
            x2_n_o_w = self.manifold.mobius_mulscaler(1.0/8, x2_n_o, self.c)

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
            target_context_feat = target_context_feat.reshape(self.nnodes*self.nrepre, self.dims[-1])

            if self.args.use_att:
                output, output_attn = self.embed_agg.forward(target_context_feat, self.embed_agg_adj)
                output = output.reshape(
                    self.nnodes, self.nrepre, self.dims[-1])[:, 0, :]

                embeddings = [x1_d_is, x1_d_os, x1_n_is, x1_n_os, x2_d_is, x2_d_os, x2_n_is, x2_n_os, output]

                return embeddings, output_attn
            else:
                output = self.embed_agg.forward(target_context_feat, self.embed_agg_adj).reshape(
                    self.nnodes, self.nrepre, self.dims[-1])[:, 0, :]

                embeddings = [x1_d_is, x1_d_os, x1_n_is, x1_n_os, x2_d_is, x2_d_os, x2_n_is, x2_n_os, output]

                return embeddings
            
        elif self.proximity == 3:
            x1_d_is = self.model1_d_i.encode(x, adj['a1_d_i_norm'])
            x1_d_os = self.model1_d_o.encode(x, adj['a1_d_o_norm'])
            x1_n_is = self.model1_n_i.encode(x, adj['a1_n_i_norm'])
            x1_n_os = self.model1_n_o.encode(x, adj['a1_n_o_norm'])
            x2_d_is = self.model2_d_i.encode(x, adj['a2_d_i_norm'])
            x2_d_os = self.model2_d_o.encode(x, adj['a2_d_o_norm'])
            x2_n_is = self.model2_n_i.encode(x, adj['a2_n_i_norm'])
            x2_n_os = self.model2_n_o.encode(x, adj['a2_n_o_norm'])
            x3_d_is = self.model3_d_i.encode(x, adj['a3_d_i_norm'])
            x3_d_os = self.model3_d_o.encode(x, adj['a3_d_o_norm'])
            x3_n_is = self.model3_n_i.encode(x, adj['a3_n_i_norm'])
            x3_n_os = self.model3_n_o.encode(x, adj['a3_n_o_norm'])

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

            ### target embedding
            target_context = torch.stack((x1_d_i, x1_d_o, x1_n_i, x1_n_o, 
                                          x2_d_i, x2_d_o, x2_n_i, x2_n_o, 
                                          x3_d_i, x3_d_o, x3_n_i, x3_n_o))
            x1_d_i_w = self.manifold.mobius_mulscaler(1.0/8, x1_d_i, self.c)
            x1_d_o_w = self.manifold.mobius_mulscaler(1.0/8, x1_d_o, self.c)
            x1_n_i_w = self.manifold.mobius_mulscaler(1.0/8, x1_n_i, self.c)
            x1_n_o_w = self.manifold.mobius_mulscaler(1.0/8, x1_n_o, self.c)
            x2_d_i_w = self.manifold.mobius_mulscaler(1.0/8, x2_d_i, self.c)
            x2_d_o_w = self.manifold.mobius_mulscaler(1.0/8, x2_d_o, self.c)
            x2_n_i_w = self.manifold.mobius_mulscaler(1.0/8, x2_n_i, self.c)
            x2_n_o_w = self.manifold.mobius_mulscaler(1.0/8, x2_n_o, self.c)
            x3_d_i_w = self.manifold.mobius_mulscaler(1.0/8, x3_d_i, self.c)
            x3_d_o_w = self.manifold.mobius_mulscaler(1.0/8, x3_d_o, self.c)
            x3_n_i_w = self.manifold.mobius_mulscaler(1.0/8, x3_n_i, self.c)
            x3_n_o_w = self.manifold.mobius_mulscaler(1.0/8, x3_n_o, self.c)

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
            target_context_feat = target_context_feat.reshape(self.nnodes*self.nrepre, self.dims[-1])

            if self.args.use_att:
                output, output_attn = self.embed_agg.forward(target_context_feat, self.embed_agg_adj)
                output = output.reshape(
                    self.nnodes, self.nrepre, self.dims[-1])[:, 0, :]

                embeddings = [x1_d_is, x1_d_os, x1_n_is, x1_n_os, 
                              x2_d_is, x2_d_os, x2_n_is, x2_n_os, 
                              x3_d_is, x3_d_os, x3_n_is, x3_n_os, output]

                return embeddings, output_attn
            else:
                output = self.embed_agg.forward(target_context_feat, self.embed_agg_adj).reshape(
                    self.nnodes, self.nrepre, self.dims[-1])[:, 0, :]

                embeddings = [x1_d_is, x1_d_os, x1_n_is, x1_n_os, 
                              x2_d_is, x2_d_os, x2_n_is, x2_n_os,
                              x3_d_is, x3_d_os, x3_n_is, x3_n_os, output]

                return embeddings
        
        
    
    
class DHYPRLayer(nn.Module):
    def __init__(self, args, manifold, dims, acts, curvatures):
        super(DHYPRLayer, self).__init__()
        self.manifold = manifold
        self.curvatures = curvatures
        hgc_layers = []
        for i in range(len(dims) - 1): 
            c_in, c_out = self.curvatures[i], self.curvatures[i + 1]
            in_dim, out_dim = dims[i], dims[i + 1]
            act = acts[i]
            hgc_layers.append(
                    HyperbolicGraphConvolution(
                        self.manifold, in_dim, out_dim, c_in, c_out, 
                        args.dropout, act, args.bias
                    )
            )
        self.layers = nn.Sequential(*hgc_layers)
        self.encode_graph = True

    def encode(self, x, adj):
        x_tan = self.manifold.proj_tan0(x, self.curvatures[0])  
        x_hyp = self.manifold.expmap0(x_tan, c=self.curvatures[0])   
        x_hyp = self.manifold.proj(x_hyp, c=self.curvatures[0])   
        
        embeddings = []
        input = (x_hyp, adj)
        for layer in self.layers:
            x_hyp = layer.forward(input)
            input = (x_hyp, adj)
            embeddings.append(x_hyp)
            
        return embeddings
    
    
class Manifold(object):
    def __init__(self):
        super().__init__()
        self.eps = 10e-8

    def sqdist(self, p1, p2, c):
        raise NotImplementedError

    def egrad2rgrad(self, p, dp, c):
        raise NotImplementedError

    def proj(self, p, c):
        raise NotImplementedError

    def proj_tan(self, u, p, c):
        raise NotImplementedError

    def proj_tan0(self, u, c):
        raise NotImplementedError

    def expmap(self, u, p, c):
        raise NotImplementedError

    def logmap(self, p1, p2, c):
        raise NotImplementedError

    def expmap0(self, u, c):
        raise NotImplementedError

    def logmap0(self, p, c):
        raise NotImplementedError

    def mobius_add(self, x, y, c, dim=-1):
        raise NotImplementedError

    def mobius_matvec(self, m, x, c):
        raise NotImplementedError

    def init_weights(self, w, c, irange=1e-5):
        raise NotImplementedError

    def inner(self, p, c, u, v=None, keepdim=False):
        raise NotImplementedError

    def ptransp(self, x, y, u, c):
        raise NotImplementedError

    def ptransp0(self, x, u, c):
        raise NotImplementedError


class ManifoldParameter(Parameter):
    def __new__(cls, data, requires_grad, manifold, c):
        return Parameter.__new__(cls, data, requires_grad)

    def __init__(self, data, requires_grad, manifold, c):
        self.c = c
        self.manifold = manifold

    def __repr__(self):
        return '{} Parameter containing:\n'.format(
            self.manifold.name) + super(Parameter, self).__repr__()
        
        
        
class PoincareBall(Manifold):
    def __init__(self, ):
        super(PoincareBall, self).__init__()
        self.name = 'PoincareBall'
        self.min_norm = 1e-15
        self.eps = {torch.float32: 4e-3, torch.float64: 1e-5}

    def sqdist(self, p1, p2, c):
        sqrt_c = c ** 0.5
        dist_c = artanh(
            sqrt_c * self.mobius_add(-p1, p2, c, dim=-1).norm(dim=-1, p=2, keepdim=False)
        )
        dist = dist_c * 2 / sqrt_c
        return dist ** 2

    def _lambda_x(self, x, c):
        x_sqnorm = torch.sum(x.data.pow(2), dim=-1, keepdim=True)
        return 2 / (1. - c * x_sqnorm).clamp_min(self.min_norm)

    def egrad2rgrad(self, p, dp, c):
        lambda_p = self._lambda_x(p, c)
        dp /= lambda_p.pow(2)
        return dp

    def proj(self, x, c):
        norm = torch.clamp_min(x.norm(dim=-1, keepdim=True, p=2), self.min_norm)
        maxnorm = (1 - self.eps[x.dtype]) / (c ** 0.5)
        cond = norm > maxnorm
        projected = x / norm * maxnorm
        return torch.where(cond, projected, x)

    def proj_tan(self, u, p, c):
        return u

    def proj_tan0(self, u, c):
        return u

    def expmap(self, u, p, c):
        sqrt_c = c ** 0.5
        u_norm = u.norm(dim=-1, p=2, keepdim=True).clamp_min(self.min_norm)
        second_term = (
                tanh(sqrt_c / 2 * self._lambda_x(p, c) * u_norm)
                * u
                / (sqrt_c * u_norm)
        )
        gamma_1 = self.mobius_add(p, second_term, c)
        return gamma_1

    def logmap(self, p1, p2, c):
        sub = self.mobius_add(-p1, p2, c)
        sub_norm = sub.norm(dim=-1, p=2, keepdim=True).clamp_min(self.min_norm)
        lam = self._lambda_x(p1, c)
        sqrt_c = c ** 0.5
        return 2 / sqrt_c / lam * artanh(sqrt_c * sub_norm) * sub / sub_norm

    def expmap0(self, u, c):
        sqrt_c = c ** 0.5
        u_norm = torch.clamp_min(u.norm(dim=-1, p=2, keepdim=True), self.min_norm)
        gamma_1 = tanh(sqrt_c * u_norm) * u / (sqrt_c * u_norm)
        return gamma_1

    def logmap0(self, p, c):
        sqrt_c = c ** 0.5
        p_norm = p.norm(dim=-1, p=2, keepdim=True).clamp_min(self.min_norm)
        scale = 1. / sqrt_c * artanh(sqrt_c * p_norm) / p_norm
        return scale * p

    def mobius_add(self, x, y, c, dim=-1):
        x2 = x.pow(2).sum(dim=dim, keepdim=True)
        y2 = y.pow(2).sum(dim=dim, keepdim=True)
        xy = (x * y).sum(dim=dim, keepdim=True)
        num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
        denom = 1 + 2 * c * xy + c ** 2 * x2 * y2
        return num / denom.clamp_min(self.min_norm)
    
    def mobius_mulscaler(self, r, x, c):
        sqrt_c = c ** 0.5
        x_norm = x.norm(dim=-1, keepdim=True, p=2).clamp_min(self.min_norm)
        res = tanh(r * artanh(sqrt_c * x_norm)) * x / (x_norm * sqrt_c)
        return res

    def mobius_matvec(self, m, x, c):
        sqrt_c = c ** 0.5
        x_norm = x.norm(dim=-1, keepdim=True, p=2).clamp_min(self.min_norm)
        mx = x @ m.transpose(-1, -2)
        mx_norm = mx.norm(dim=-1, keepdim=True, p=2).clamp_min(self.min_norm)
        res_c = tanh(mx_norm / x_norm * artanh(sqrt_c * x_norm)) * mx / (mx_norm * sqrt_c)
        cond = (mx == 0).prod(-1, keepdim=True, dtype=torch.uint8)
        res_0 = torch.zeros(1, dtype=res_c.dtype, device=res_c.device)
        res = torch.where(cond, res_0, res_c)
        return res

    def init_weights(self, w, c, irange=1e-5):
        w.data.uniform_(-irange, irange)
        return w

    def _gyration(self, u, v, w, c, dim: int = -1):
        u2 = u.pow(2).sum(dim=dim, keepdim=True)
        v2 = v.pow(2).sum(dim=dim, keepdim=True)
        uv = (u * v).sum(dim=dim, keepdim=True)
        uw = (u * w).sum(dim=dim, keepdim=True)
        vw = (v * w).sum(dim=dim, keepdim=True)
        c2 = c ** 2
        a = -c2 * uw * v2 + c * vw + 2 * c2 * uv * vw
        b = -c2 * vw * u2 - c * uw
        d = 1 + 2 * c * uv + c2 * u2 * v2
        return w + 2 * (a * u + b * v) / d.clamp_min(self.min_norm)

    def inner(self, x, c, u, v=None, keepdim=False):
        if v is None:
            v = u
        lambda_x = self._lambda_x(x, c)
        return lambda_x ** 2 * (u * v).sum(dim=-1, keepdim=keepdim)

    def ptransp(self, x, y, u, c):
        lambda_x = self._lambda_x(x, c)
        lambda_y = self._lambda_x(y, c)
        return self._gyration(y, -x, u, c) * lambda_x / lambda_y

    def ptransp_(self, x, y, u, c):
        lambda_x = self._lambda_x(x, c)
        lambda_y = self._lambda_x(y, c)
        return self._gyration(y, -x, u, c) * lambda_x / lambda_y

    def ptransp0(self, x, u, c):
        lambda_x = self._lambda_x(x, c)
        return 2 * u / lambda_x.clamp_min(self.min_norm)

    def to_hyperboloid(self, x, c):
        K = 1./ c
        sqrtK = K ** 0.5
        sqnorm = torch.norm(x, p=2, dim=1, keepdim=True) ** 2
        return sqrtK * torch.cat([K + sqnorm, 2 * sqrtK * x], dim=1) / (K - sqnorm)