import math
import random
import torch
from torch import nn
from torch.nn import functional as F
import torch.nn.init as init
import numpy as np
import igraph
import pdb

# This file implements several VAE models for DAGs, including SVAE, GraphRNN, DVAE, GCN etc.

'''
    String Variational Autoencoder (S-VAE). Treat DAGs as sequences of node descriptors. 
    A node descriptor is the concatenation of the node type's one-hot encoding and its 
    bit connections from other nodes. Nodes in a sequence are in a topological order.
'''
class SVAE(nn.Module):
    def __init__(self, max_n, nvt, START_TYPE, END_TYPE, hs=501, nz=56, bidirectional=False):
        super(SVAE, self).__init__()
        self.max_n = max_n  # maximum number of vertices
        self.nvt = nvt  # number of vertex types
        self.xs = (nvt + max_n-1)  # size of input x for GRU,
                                   # [one_hot(vertex_type), bit(connections)]
        self.START_TYPE = START_TYPE
        self.END_TYPE = END_TYPE
        self.hs = hs  # hidden state size of each vertex
        self.nz = nz  # size of latent representation z
        self.gs = hs  # graph state size
        self.bidir = bidirectional  # whether to use bidirectional encoding
        self.device = None

        # 0. encoding-related
        self.grue = nn.GRU(self.xs, hs, batch_first=True, bidirectional=self.bidir)  # encoder GRU
        self.fc1 = nn.Linear(self.gs, nz)  # latent mean
        self.fc2 = nn.Linear(self.gs, nz)  # latent logvar
            
        # 1. decoding-related
        self.grud = nn.GRU(hs, hs, batch_first=True)  # decoder GRU
        self.fc3 = nn.Linear(nz, hs)  # from latent z to initial hidden state h0
        self.add_vertex = nn.Sequential(
                nn.Linear(self.hs, self.hs), 
                nn.ReLU(), 
                nn.Linear(self.hs, self.nvt), 
                )
        self.add_edges = nn.Sequential(
                nn.Linear(self.hs, self.hs), 
                nn.ReLU(), 
                nn.Linear(self.hs, self.max_n - 1), 
                )

        # 2. bidir-related, to unify sizes
        if self.bidir:
            self.hg_unify = nn.Sequential(
                    nn.Linear(self.hs * 2, self.hs), 
                    )
            self.hv_unify = nn.Sequential(
                    nn.Linear(self.hs * 2, self.hs), 
                    )

        # 3. other
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()

    def get_device(self):
        if self.device is None:
            self.device = next(self.parameters()).device
        return self.device
    
    def _get_zeros(self, n, length):
        return torch.zeros(n, length).to(self.get_device()) # get a zero hidden state

    def _get_zero_hidden(self, n=1):
        return self._get_zeros(n, self.hs) # get a zero hidden state

    def _one_hot(self, idx, length):
        if type(idx) in [list, range]:
            if idx == []:
                return None
            idx = torch.LongTensor(idx).unsqueeze(0).t()
            x = torch.zeros((len(idx), length)).scatter_(1, idx, 1).to(self.get_device())
        else:
            idx = torch.LongTensor([idx]).unsqueeze(0)
            x = torch.zeros((1, length)).scatter_(1, idx, 1).to(self.get_device())
        return x

    def _collate_fn(self, G):
        # create mini_batch of tensors from list G by padding
        # each graph g is a 1 * (n_vertex - 1) * (n_types + n_vertex-1) tensor
        # pad all to 1 * (max_n - 1) * (n_types + max_n-1) tensors
        if type(G) != list:
            G = [G]
        G_new = []
        for g in G:
            if g.shape[1] < self.max_n - 1:
                padding = torch.zeros(1, self.max_n-1-g.shape[1], g.shape[2]).to(self.get_device())
                padding[0, :, self.START_TYPE] = 1  # use start type's bit to indicate padding 
                                                    # nodes (since start types are never predicted)
                g = torch.cat([g, padding], 1)
            if g.shape[2] < self.xs:
                padding = torch.zeros(1, g.shape[1], self.xs-g.shape[2]).to(self.get_device())
                g = torch.cat([g, padding], 2)  # pad zeros to indicate no connections to padding 
                                                # nodes
            G_new.append(g)
        return torch.cat(G_new, 0)

    def encode(self, G):
        # G: [batch_size * max_n-1 * xs]
        _, Hn = self.grue(G)
        Hg = Hn.view(Hn.shape[1], -1)   # Hn's second dimension is "batch"
        if self.bidir:
            Hg = self.hg_unify(Hg)
        mu, logvar = self.fc1(Hg), self.fc2(Hg) 
        return mu, logvar

    def reparameterize(self, mu, logvar, eps_scale=0.01):
        #return mu
        if self.training:
            std = logvar.mul(0.5).exp_()
            eps = torch.randn_like(std) * eps_scale
            return eps.mul(std).add_(mu)
        else:
            return mu

    def _decode(self, z):
        H0 = self.relu(self.fc3(z))
        H_in = H0.unsqueeze(1).expand(-1, self.max_n - 1, -1)
        H_out, _ = self.grud(H_in)
        type_scores = self.add_vertex(H_out)  # batch * max_n-1 * nvt
        edge_scores = self.sigmoid(self.add_edges(H_out))  # batch * max_n-1 * max_n-1
        return type_scores, edge_scores

    def decode(self, z):
        type_scores, edge_scores = self._decode(z)
        return self.construct_igraph(type_scores, edge_scores)

    def loss(self, mu, logvar, G_true, beta=0.005):
        # G_true: [batch_size * max_n-1 * xs]
        z = self.reparameterize(mu, logvar)
        type_scores, edge_scores = self._decode(z)
        res = 0
        _, true_types = torch.max(G_true[:, :, :self.nvt], 2)
        res += F.cross_entropy(type_scores.transpose(1, 2), true_types, reduction='sum')
        true_edges = G_true[:, :, self.nvt:]
        res += F.binary_cross_entropy(edge_scores, true_edges, reduction='sum')
        kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return res + beta*kld, res, kld

    def construct_igraph(self, type_scores, edge_scores, stochastic=True):
        # construct igraphs from node type and edge scores
        # note that when stochastic=True, type_scores should be raw scores before softmax, 
        # and edge_scores should probabilities between [0, 1] (after sigmoid)
        assert(type_scores.shape[:2] == edge_scores.shape[:2])
        if stochastic:
            type_probs = F.softmax(type_scores, 2).cpu().detach().numpy()
        G = []
        for gi in range(len(type_scores)):
            g = igraph.Graph(directed=True)
            g.add_vertex(type=self.START_TYPE)
            for vj in range(1, self.max_n):
                if vj == self.max_n - 1:
                    new_type = self.END_TYPE
                else:
                    if stochastic:
                        new_type = np.random.choice(range(self.nvt), p=type_probs[gi][vj-1])
                    else:
                        new_type = torch.argmax(type_scores[gi][vj-1], 0).item()
                g.add_vertex(type=new_type)
                if new_type == self.END_TYPE:  
                    end_vertices = set([v.index for v in g.vs.select(_outdegree_eq=0) 
                                        if v.index != g.vcount()-1])
                    for v in end_vertices:
                        g.add_edge(v, vj)
                    break
                else:
                    for ek in range(vj):
                        ek_score = edge_scores[gi][vj-1][ek].item()
                        if stochastic:
                            if np.random.random_sample() < ek_score:
                                g.add_edge(ek, vj)
                        else:
                            if ek_score > 0.5:
                                g.add_edge(ek, vj)
            G.append(g)
        return G

    def forward(self, G):
        mu, logvar = self.encode(G)
        loss, _, _ = self.loss(mu, logvar, G)
        return loss

    def encode_decode(self, G):
        mu, logvar = self.encode(G)
        z = self.reparameterize(mu, logvar)
        return self.decode(z)
    
    def generate_sample(self, n):
        sample = torch.randn(n, self.nz).to(self.get_device())
        G = self.decode(sample)
        return G


'''
    One-shot version of S-VAE. Encode/decode the entire matrix in one shot.
'''
class SVAE_oneshot(SVAE):
    def __init__(self, max_n, nvt, START_TYPE, END_TYPE, hs=1002, nz=112, bidirectional=False):
        super(SVAE_oneshot, self).__init__(max_n, nvt, START_TYPE, END_TYPE, hs, nz, bidirectional)
        self.encoder_nn = nn.Sequential(
                nn.Linear((max_n-1) * self.xs, 2 * (max_n-1) * self.xs), 
                nn.ReLU(), 
                nn.Linear(2 * (max_n-1) * self.xs, self.gs), 
                )
        self.decoder_nn = nn.Sequential(
                nn.Linear(hs, 2 * hs), 
                nn.ReLU(), 
                nn.Linear(2 * hs, (max_n-1) * self.xs), 
                )

    def encode(self, G):
        # G: [batch_size * max_n-1 * xs]
        Hg = self.relu(self.encoder_nn(G.view(len(G), -1)))
        mu, logvar = self.fc1(Hg), self.fc2(Hg) 
        return mu, logvar

    def _decode(self, z):
        H0 = self.relu(self.fc3(z))
        scores = self.decoder_nn(H0).view(len(z), self.max_n-1, -1)
        type_scores = scores[:, :, :self.nvt]  # batch * max_n-1 * nvt
        edge_scores = self.sigmoid(scores[:, :, self.nvt:])  # batch * max_n-1 * max_n-1
        return type_scores, edge_scores


'''
    S-VAE with GraphRNN as the decoder. Encode/decode the entries of each adjacency row using 
    another GRU. Use a topological order (instead of BFS) to generate nodes.
    Use teacher forcing during training (use ground truth nodes/edges in each step).
'''
class SVAE_GraphRNN(SVAE):
    def __init__(self, max_n, nvt, START_TYPE, END_TYPE, hs=501, nz=56, bidirectional=False):
        super(SVAE_GraphRNN, self).__init__(max_n, nvt, START_TYPE, END_TYPE, hs, nz, bidirectional)
        self.num_dirs = 2 if self.bidir else 1
        self.num_layers = 1
        self.grud = nn.GRU(self.xs, hs, num_layers=self.num_layers, batch_first=True, bidirectional=self.bidir)  # encoder GRU (graph level)
        self.grud_edge = nn.GRU(1, hs, num_layers=self.num_layers, batch_first=True, bidirectional=self.bidir)  # encoder GRU (edge level)

        self.add_edge = nn.Sequential(
                nn.Linear(self.hs, self.hs), 
                nn.ReLU(), 
                nn.Linear(self.hs, 1), 
                )

    def _decode(self, z):
        H0 = self.relu(self.fc3(z))  # batch * hs
        H0_graph = H0.unsqueeze(0).expand(self.num_dirs*self.num_layers, -1, -1).contiguous()
        input_graph_level = self._get_zeros(len(z), self.xs).unsqueeze(1)  # batch * 1 * xs
        type_scores, edge_scores = [], []
        for vi in range(self.max_n-1):
            output_graph_level, _ = self.grud(input_graph_level, H0_graph)  # batch * 1 * (hs*num_dirs)
            if self.bidir:
                output_graph_level = self.hg_unify(output_graph_level)  # batch * 1 * hs
            H0_graph = output_graph_level.permute(1, 0, 2)  # 1 * batch * hs
            H0_graph = H0_graph.expand(self.num_dirs*self.num_layers, -1, -1).contiguous()
            type_score = self.add_vertex(output_graph_level)  # batch * 1 * nvt
            type_prob = F.softmax(type_score, 2).squeeze(1)  # batch * nvt
            new_type = torch.multinomial(type_prob, 1)  # batch * 1
            type_score = self._one_hot(new_type.reshape(-1).tolist(), self.nvt).unsqueeze(1)  # batch * 1 * nvt
            type_scores.append(type_score)
            H0_edge = output_graph_level.permute(1, 0, 2)  # 1 * batch * hs
            H0_edge = H0_edge.expand(self.num_dirs*self.num_layers, -1, -1).contiguous()
            input_edge_level = self._get_zeros(len(z), 1).unsqueeze(1)  # batch * 1 * 1
            edge_score = []
            for ej in range(self.max_n-1):
                output_edge_level, _ = self.grud_edge(input_edge_level, H0_edge)  # batch * 1 * (hs*num_dirs)
                if self.bidir:
                    output_edge_level = self.hv_unify(output_edge_level)  # batch * 1 * hs
                H0_edge = output_edge_level.permute(1, 0, 2)
                H0_edge = H0_edge.expand(self.num_dirs*self.num_layers, -1, -1).contiguous()
                edge_score_j = self.sigmoid(self.add_edge(output_edge_level)).detach()  # batch * 1 * 1
                # sample edge j of node i
                edge_score_j = np.random.random_sample((len(z), 1, 1)) < edge_score_j
                edge_score_j = edge_score_j.type(torch.FloatTensor).to(self.get_device())
                edge_score.append(edge_score_j)
                input_edge_level = edge_score_j
            edge_score = torch.cat(edge_score, 2)  # batch * 1 * max_n-1
            edge_scores.append(edge_score)
            input_graph_level = torch.cat([type_score, edge_score], 2)  # batch * 1 * xs

        type_scores = torch.cat(type_scores, 1)  # batch * max_n-1 * nvt
        edge_scores = torch.cat(edge_scores, 1)  # batch * max_n-1 * max_n-1

        return type_scores, edge_scores

    def decode(self, z):
        type_scores, edge_scores = self._decode(z)
        return self.construct_igraph(type_scores, edge_scores, stochastic=False)

    def loss(self, mu, logvar, G_true, beta=0.005):
        # G_true: [batch_size * max_n-1 * xs]
        # use teacher forcing to train (feed groundtruth at each step instead of prediction)
        z = self.reparameterize(mu, logvar)
        H0 = self.relu(self.fc3(z))  # batch * hs
        Input_graph_level = G_true[:, :-1, :].contiguous()
        Input_graph_level = torch.cat([self._get_zeros(len(z), self.xs).unsqueeze(1), Input_graph_level], 1)  # pad initial zeros
        H0_graph = H0.unsqueeze(0).expand(self.num_dirs*self.num_layers, -1, -1).contiguous()
        Output_graph_level, _ = self.grud(Input_graph_level, H0_graph)  # batch * max_n-1 * (hs*num_dirs)
        if self.bidir:
            Output_graph_level = self.hg_unify(Output_graph_level)  # batch * max_n-1 * hs
        type_scores = self.add_vertex(Output_graph_level)  # batch * max_n-1 * nvt

        # merge node dimension with batch dimension as the "new" batch dimension for parallel computing
        H0_edge = Output_graph_level
        H0_edge = H0_edge.reshape(1, -1, self.hs)  # 1 * (batch * max_n-1) * hs
        H0_edge = H0_edge.expand(self.num_dirs*self.num_layers, -1, -1).contiguous()
        Input_edge_level = G_true[:, :, self.nvt:-1]
        Input_edge_level = torch.cat([self._get_zeros(len(z), self.max_n-1).unsqueeze(2), Input_edge_level], 2)  # pad initial zeros
        Input_edge_level = Input_edge_level.reshape(-1, self.max_n-1, 1).contiguous()  # (batch * max_n-1) * max_n-1 * 1
        Output_edge_level, _ = self.grud_edge(Input_edge_level, H0_edge)  # (batch * max_n-1) * max_n-1 * (hs * num_dirs)
        if self.bidir:
            Output_edge_level = self.hv_unify(Output_edge_level)  # (batch * max_n-1) * max_n-1 * hs
        edge_scores = self.sigmoid(self.add_edge(Output_edge_level))  # (batch * max_n-1) * max_n-1 * 1
        edge_scores = edge_scores.reshape(-1, self.max_n-1, self.max_n-1)

        res = 0
        _, true_types = torch.max(G_true[:, :, :self.nvt], 2)
        res += F.cross_entropy(type_scores.transpose(1, 2), true_types, reduction='sum')
        true_edges = G_true[:, :, self.nvt:]
        res += F.binary_cross_entropy(edge_scores, true_edges, reduction='sum')
        kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return res + beta*kld, res, kld


'''
    GraphRNN decoder using a random BFS order
'''
from collections import deque
class SVAE_GraphRNN_BFS(SVAE):
    def __init__(self, max_n, nvt, START_TYPE, END_TYPE, hs=501, nz=56, bidirectional=False):
        super(SVAE_GraphRNN_BFS, self).__init__(max_n, nvt, START_TYPE, END_TYPE, hs, nz, bidirectional)
        self.num_dirs = 2 if self.bidir else 1
        self.num_layers = 1
        self.xs = (nvt + max_n)  # size of input x for GRU,
                                 # [one_hot(vertex_type), bit(connections)]
        self.grue = nn.GRU(self.xs, hs, batch_first=True, bidirectional=self.bidir)  # encoder GRU
        self.grud = nn.GRU(self.xs, hs, num_layers=self.num_layers, batch_first=True, bidirectional=self.bidir)  # decoder GRU (graph level)
        self.grud_edge = nn.GRU(1, hs, num_layers=self.num_layers, batch_first=True, bidirectional=self.bidir)  # decoder GRU (edge level)

        self.add_edge = nn.Sequential(
                nn.Linear(self.hs, self.hs), 
                nn.ReLU(), 
                nn.Linear(self.hs, 1), 
                )

    def bfs(self, adj, feat):
        n = len(adj)
        queue = deque([random.randint(0, n-1)])
        visited = set()
        order = []
        while queue:
            cur = queue.popleft()
            if cur in visited:
                continue
            order.append(cur)
            visited.add(cur)
            successors = adj[cur].nonzero().flatten().tolist()
            predecessors = adj[:, cur].nonzero().flatten().tolist()
            neis = set(successors + predecessors)
            neis = neis - visited
            for x in neis:
                queue.append(x)
        return adj[order, :][:, order], feat[order]

    def G_to_adjfeat(self, G):
        # convert SVAE's G tensor to adjacency matrix and node features
        assert(G.shape[0]==1)
        G = G[0]
        pad = torch.zeros(1, self.nvt).to(G.device)
        pad[:, 0] = 1
        input_features = torch.cat([pad, G[:, :self.nvt]], 0)  # add the start node
        pad2 = torch.zeros(self.max_n-1, 1).to(G.device)
        adj = torch.cat([pad2, G[:, self.nvt:].permute(1, 0)], 1)
        pad3 = torch.zeros(1, self.max_n).to(G.device)
        adj = torch.cat([adj, pad3], 0)
        return adj, input_features

    def adjfeat_to_G(self, adj, feat):
        # the new G tensor contains starting node as well as connections of last node
        adj = adj.permute(1, 0)
        return torch.cat([feat, adj], 1).unsqueeze(0)

    def _collate_fn(self, G):
        # create mini_batch of tensors from list G by padding
        # each graph g is a 1 * (n_vertex - 1) * (n_types + n_vertex-1) tensor
        # first transform each g into its node features and adj matrix
        # then each graph is permuted by a bfs node order
        # pad all to 1 * (max_n) * (n_types + max_n) tensors
        G_new = []
        for g in G:
            # apply a bfs ordering to nodes
            adj, feat = self.G_to_adjfeat(g)
            g = self.adjfeat_to_G(*self.bfs(adj, feat))  # 1 * n_vertex * (n_types + n_vertex)
            if g.shape[1] < self.max_n:
                padding = torch.zeros(1, self.max_n-g.shape[1], g.shape[2]).to(self.get_device())
                padding[0, :, self.START_TYPE] = 1  # treat padding nodes as start_type
                g = torch.cat([g, padding], 1)  # 1 * max_n * (n_types + n_vertex)
            if g.shape[2] < self.xs:
                padding = torch.zeros(1, g.shape[1], self.xs-g.shape[2]).to(self.get_device())
                g = torch.cat([g, padding], 2)  # pad zeros to indicate no connections to padding 
                                                # nodes, g: 1 * max_n * xs
            G_new.append(g)
        return torch.cat(G_new, 0)

    def _decode(self, z):
        H0 = self.relu(self.fc3(z))  # batch * hs
        H0_graph = H0.unsqueeze(0).expand(self.num_dirs*self.num_layers, -1, -1).contiguous()
        input_graph_level = self._get_zeros(len(z), self.xs).unsqueeze(1)  # batch * 1 * xs
        type_scores, edge_scores = [], []
        for vi in range(self.max_n):
            output_graph_level, _ = self.grud(input_graph_level, H0_graph)  # batch * 1 * (hs*num_dirs)
            if self.bidir:
                output_graph_level = self.hg_unify(output_graph_level)  # batch * 1 * hs
            H0_graph = output_graph_level.permute(1, 0, 2)  # 1 * batch * hs
            H0_graph = H0_graph.expand(self.num_dirs*self.num_layers, -1, -1).contiguous()
            type_score = self.add_vertex(output_graph_level)  # batch * 1 * nvt
            type_prob = F.softmax(type_score, 2).squeeze(1)  # batch * nvt
            new_type = torch.multinomial(type_prob, 1)  # batch * 1
            type_score = self._one_hot(new_type.reshape(-1).tolist(), self.nvt).unsqueeze(1)  # batch * 1 * nvt
            type_scores.append(type_score)
            H0_edge = output_graph_level.permute(1, 0, 2)  # 1 * batch * hs
            H0_edge = H0_edge.expand(self.num_dirs*self.num_layers, -1, -1).contiguous()
            input_edge_level = self._get_zeros(len(z), 1).unsqueeze(1)  # batch * 1 * 1
            edge_score = []
            for ej in range(self.max_n):
                output_edge_level, _ = self.grud_edge(input_edge_level, H0_edge)  # batch * 1 * (hs*num_dirs)
                if self.bidir:
                    output_edge_level = self.hv_unify(output_edge_level)  # batch * 1 * hs
                H0_edge = output_edge_level.permute(1, 0, 2)
                H0_edge = H0_edge.expand(self.num_dirs*self.num_layers, -1, -1).contiguous()
                edge_score_j = self.sigmoid(self.add_edge(output_edge_level)).detach()  # batch * 1 * 1
                # sample edge j of node i
                edge_score_j = np.random.random_sample((len(z), 1, 1)) < edge_score_j
                edge_score_j = edge_score_j.type(torch.FloatTensor).to(self.get_device())
                edge_score.append(edge_score_j)
                input_edge_level = edge_score_j
            edge_score = torch.cat(edge_score, 2)  # batch * 1 * max_n
            edge_scores.append(edge_score)
            input_graph_level = torch.cat([type_score, edge_score], 2)  # batch * 1 * xs

        type_scores = torch.cat(type_scores, 1)  # batch * max_n * nvt
        edge_scores = torch.cat(edge_scores, 1)  # batch * max_n * max_n

        return type_scores, edge_scores

    def decode(self, z):
        type_scores, edge_scores = self._decode(z)
        # the _decode is already stochastic, so set stochastic=Falsle
        return self.construct_igraph(type_scores, edge_scores, stochastic=False)

    def loss(self, mu, logvar, G_true, beta=0.005):
        # G_true: [batch_size * max_n * xs]
        # use teacher forcing to train (feed groundtruth at each step instead of prediction)
        z = self.reparameterize(mu, logvar)
        H0 = self.relu(self.fc3(z))  # batch * hs
        Input_graph_level = G_true[:, :-1, :].contiguous()
        Input_graph_level = torch.cat([self._get_zeros(len(z), self.xs).unsqueeze(1), Input_graph_level], 1)  # pad initial zeros
        H0_graph = H0.unsqueeze(0).expand(self.num_dirs*self.num_layers, -1, -1).contiguous()
        Output_graph_level, _ = self.grud(Input_graph_level, H0_graph)  # batch * max_n * (hs*num_dirs)
        if self.bidir:
            Output_graph_level = self.hg_unify(Output_graph_level)  # batch * max_n * hs
        type_scores = self.add_vertex(Output_graph_level)  # batch * max_n * nvt

        # merge node dimension with batch dimension as the "new" batch dimension for parallel computing
        H0_edge = Output_graph_level
        H0_edge = H0_edge.reshape(1, -1, self.hs)  # 1 * (batch * max_n) * hs
        H0_edge = H0_edge.expand(self.num_dirs*self.num_layers, -1, -1).contiguous()
        Input_edge_level = G_true[:, :, self.nvt:-1]
        Input_edge_level = torch.cat([self._get_zeros(len(z), self.max_n).unsqueeze(2), Input_edge_level], 2)  # pad initial zeros
        Input_edge_level = Input_edge_level.reshape(-1, self.max_n, 1).contiguous()  # (batch * max_n) * max_n * 1
        Output_edge_level, _ = self.grud_edge(Input_edge_level, H0_edge)  # (batch * max_n) * max_n * (hs * num_dirs)
        if self.bidir:
            Output_edge_level = self.hv_unify(Output_edge_level)  # (batch * max_n) * max_n * hs
        edge_scores = self.sigmoid(self.add_edge(Output_edge_level))  # (batch * max_n) * max_n * 1
        edge_scores = edge_scores.reshape(-1, self.max_n, self.max_n)

        res = 0
        _, true_types = torch.max(G_true[:, :, :self.nvt], 2)
        res += F.cross_entropy(type_scores.transpose(1, 2), true_types, reduction='sum')
        true_edges = G_true[:, :, self.nvt:]
        res += F.binary_cross_entropy(edge_scores, true_edges, reduction='sum')
        kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return res + beta*kld, res, kld

    def construct_igraph(self, type_scores, edge_scores, stochastic=True):
        # construct igraphs from node type and edge scores
        # note that when stochastic=True, type_scores should be raw scores before softmax, 
        # and edge_scores should probabilities between [0, 1] (after sigmoid)
        assert(type_scores.shape[:2] == edge_scores.shape[:2])
        if stochastic:
            type_probs = F.softmax(type_scores, 2).cpu().detach().numpy()
        G = []
        for gi in range(len(type_scores)):
            # add vertices
            g = igraph.Graph(directed=True)
            for vj in range(self.max_n):
                if stochastic:
                    new_type = np.random.choice(range(self.nvt), p=type_probs[gi][vj])
                else:
                    new_type = torch.argmax(type_scores[gi][vj], 0).item()
                g.add_vertex(type=new_type)
            # add edges
            output_vertex = None
            for vj in range(self.max_n):
                for ek in range(self.max_n):
                    ek_score = edge_scores[gi][vj][ek].item()
                    if stochastic:
                        if np.random.random_sample() < ek_score:
                            g.add_edge(ek, vj)
                    else:
                        if ek_score > 0.5:
                            g.add_edge(ek, vj)
            # apply a topological order to g (otherwise some validity test doesn't work)
            if g.is_dag():
                topo_order = g.topological_sorting()
                perm = [-1] * len(topo_order)
                for i in range(len(perm)):
                    perm[topo_order[i]] = i
                g = g.permute_vertices(perm) 
            G.append(g)
        return G