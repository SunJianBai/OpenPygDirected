import torch
import torch.nn as nn
import random

from models.complex_act import ComReLU, projection, batched_semi_loss


class ComplexContrastiveGraphConvolution(nn.Module):
    def __init__(self, feat_dim, hidden_dim, output_dim, dropout, batch_size, tau, task_level):
        super(ComplexContrastiveGraphConvolution, self).__init__()
        self.real_adj_1 = None
        self.imag_adj_1 = None
        self.real_adj_2 = None
        self.imag_adj_2 = None
        self.query_edges = None

        self.batch_size = batch_size
        self.tau = tau
        self.comrelu = ComReLU()
        self.dropout = nn.Dropout(dropout)

        self.real_imag_prop_fc1 = nn.Linear(feat_dim, hidden_dim)
        self.real_imag_prop_fc2 = nn.Linear(hidden_dim, hidden_dim)

        if task_level == "node":
            self.one_dim_conv = nn.Linear(hidden_dim*2, hidden_dim)
        else:
            self.real_imag_linear = nn.Linear(hidden_dim*4, hidden_dim)
            
        self.prediction_layer = nn.Linear(hidden_dim*2, output_dim)
        self.projection_fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.projection_fc2 = nn.Linear(hidden_dim, hidden_dim)

    def projection(self, z):
        z = nn.functional.elu(self.projection_fc1(z))
        return self.projection_fc2(z)

    def sim(self, z1, z2):
        z1 = nn.functional.normalize(z1)
        z2 = nn.functional.normalize(z2)
        return torch.mm(z1, z2.t())

    def semi_loss(self, z1, z2):
        f = lambda x: torch.exp(x / self.tau)
        refl_sim = f(self.sim(z1, z1))
        between_sim = f(self.sim(z1, z2))

        return -torch.log(between_sim.diag() / (refl_sim.sum(1) + between_sim.sum(1) - refl_sim.diag()))

    def batch_semi_loss(self, z1, z2, batch_size):
        num_nodes = z1.size(0)
        idx = random.sample(list(range(num_nodes)),batch_size)
        z1, z2 = z1[idx], z2[idx]
        return self.semi_loss(z1,z2)

    def forward(self, real_feature, imag_feature, train_flag):
        real_real_x_prop, imag_imag_x_prop = torch.mm(self.real_adj_1, real_feature), torch.mm(self.imag_adj_1, imag_feature)
        imag_real_x_prop, real_imag_x_prop = torch.mm(self.real_adj_1, real_feature), torch.mm(self.imag_adj_1, imag_feature)

        real_real_x = self.real_imag_prop_fc1(real_real_x_prop)
        imag_imag_x = self.real_imag_prop_fc1(imag_imag_x_prop)
        imag_real_x = self.real_imag_prop_fc1(imag_real_x_prop)
        real_imag_x = self.real_imag_prop_fc1(real_imag_x_prop)

        layer1_out_real = real_real_x - imag_imag_x
        layer1_out_imag = imag_real_x + real_imag_x
        layer1_out_real, layer1_out_imag = self.comrelu(layer1_out_real, layer1_out_imag)
        layer1_out_real, layer1_out_imag = self.dropout(layer1_out_real), self.dropout(layer1_out_imag)

        real_real_x_prop, imag_imag_x_prop = torch.mm(self.real_adj_1, layer1_out_real), torch.mm(self.imag_adj_1, layer1_out_imag)
        imag_real_x_prop, real_imag_x_prop = torch.mm(self.real_adj_1, layer1_out_real), torch.mm(self.imag_adj_1, layer1_out_imag)

        real_real_x = self.real_imag_prop_fc2(real_real_x_prop)
        imag_imag_x = self.real_imag_prop_fc2(imag_imag_x_prop)
        imag_real_x = self.real_imag_prop_fc2(imag_real_x_prop)
        real_imag_x = self.real_imag_prop_fc2(real_imag_x_prop)

        layer2_out_real = real_real_x - imag_imag_x
        layer2_out_imag = imag_real_x + real_imag_x
        real_x, imag_x = self.comrelu(layer2_out_real, layer2_out_imag)
        real_x, imag_x = self.dropout(real_x), self.dropout(imag_x)

        if self.query_edges is None:
            x1 = torch.cat((real_x, imag_x), dim=-1)
            x1 = self.one_dim_conv(x1)
        else:
            x1 = torch.cat((real_x[self.query_edges[:, 0]], real_x[self.query_edges[:, 1]], imag_x[self.query_edges[:, 0]], imag_x[self.query_edges[:, 1]]), dim=-1)
            x1 = self.real_imag_linear(x1)

        real_real_x_prop, imag_imag_x_prop = torch.mm(self.real_adj_2, real_feature), torch.mm(self.imag_adj_2, imag_feature)
        imag_real_x_prop, real_imag_x_prop = torch.mm(self.real_adj_2, real_feature), torch.mm(self.imag_adj_2, imag_feature)

        real_real_x = self.real_imag_prop_fc1(real_real_x_prop)
        imag_imag_x = self.real_imag_prop_fc1(imag_imag_x_prop)
        imag_real_x = self.real_imag_prop_fc1(imag_real_x_prop)
        real_imag_x = self.real_imag_prop_fc1(real_imag_x_prop)

        layer1_out_real = real_real_x - imag_imag_x
        layer1_out_imag = imag_real_x + real_imag_x
        layer1_out_real, layer1_out_imag = self.comrelu(layer1_out_real, layer1_out_imag)
        layer1_out_real, layer1_out_imag = self.dropout(layer1_out_real), self.dropout(layer1_out_imag)

        real_real_x_prop, imag_imag_x_prop = torch.mm(self.real_adj_2, layer1_out_real), torch.mm(self.imag_adj_2, layer1_out_imag)
        imag_real_x_prop, real_imag_x_prop = torch.mm(self.real_adj_2, layer1_out_real), torch.mm(self.imag_adj_2, layer1_out_imag)

        real_real_x = self.real_imag_prop_fc2(real_real_x_prop)
        imag_imag_x = self.real_imag_prop_fc2(imag_imag_x_prop)
        imag_real_x = self.real_imag_prop_fc2(imag_real_x_prop)
        real_imag_x = self.real_imag_prop_fc2(real_imag_x_prop)

        layer2_out_real = real_real_x - imag_imag_x
        layer2_out_imag = imag_real_x + real_imag_x
        real_x, imag_x = self.comrelu(layer2_out_real, layer2_out_imag)
        real_x, imag_x = self.dropout(real_x), self.dropout(imag_x)

        if self.query_edges is None:
            x2 = torch.cat((real_x, imag_x), dim=-1)
            x2 = self.one_dim_conv(x2)
        else:
            x2 = torch.cat((real_x[self.query_edges[:, 0]], real_x[self.query_edges[:, 1]], imag_x[self.query_edges[:, 0]], imag_x[self.query_edges[:, 1]]), dim=-1)
            x2 = self.real_imag_linear(x2)

        x = torch.cat((x1, x2), dim=-1)
        x = self.prediction_layer(x)

        if train_flag is not None:
            h1 = self.projection(x1)
            h2 = self.projection(x2)

            l1 = self.batch_semi_loss(h1, h2, self.batch_size)
            l2 = self.batch_semi_loss(h2, h1, self.batch_size)

            ret = (l1 + l2) * 0.5

            return x, ret.mean()
        
        else:
            return x


class PprApproxContrastiveGraphConvolution(nn.Module):
    def __init__(self, feat_dim, hidden_dim, pro_dim, dropout, loss_batch, tau):
        super(PprApproxContrastiveGraphConvolution, self).__init__()
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.batch_size = loss_batch
        self.tau = tau

        self.lin1 = nn.Linear(feat_dim, 2 * hidden_dim)
        self.lin2 = nn.Linear(2 * hidden_dim, hidden_dim)
        self.pro1 = nn.Linear(hidden_dim, pro_dim)
        self.pro2 = nn.Linear(pro_dim, hidden_dim)

    def forward(self, feature, adj):
        x = self.lin1(feature)
        x = torch.mm(adj, x)
        x = self.relu(x)
        x = self.dropout(x)
        
        x = self.lin2(x)
        x = torch.mm(adj, x)
        x = self.relu(x)
        x = self.dropout(x)
        
        return x
    
    def loss(self, output1, output2):
        h1, h2 = projection(self.pro1, self.pro2, output1), projection(self.pro1, self.pro2, output2)
        l1, l2 = batched_semi_loss(h1, h2, self.batch_size, self.tau), batched_semi_loss(h2, h1, self.batch_size, self.tau)
        loss = (l1 + l2) * 0.5
        return loss.mean()
