import torch
import torch.nn as nn

from models.complex_act import ComReLU, RGTEU
from models.utils import complex_kaiming_uniform_


class ComplexLogisticRegression(nn.Module):
    def __init__(self, feat_dim, edge_dim, output_dim, dropout, task_level):
        super(ComplexLogisticRegression, self).__init__()
        self.real_adj = None
        self.imag_adj = None
        self.query_edges = None
        self.dropout = nn.Dropout(dropout)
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
        if self.query_edges is None:
            x = torch.cat((real_x, imag_x), dim=-1)
            x = self.one_dim_conv(x)
            return x
        else:
            x = torch.cat((real_x[self.query_edges[:, 0]], real_x[self.query_edges[:, 1]], imag_x[self.query_edges[:, 0]], imag_x[self.query_edges[:, 1]]), dim=-1)
            x = self.dropout(x)
            x = self.real_imag_linear(x)
            return x


class ComplexMultiLayerPerceptron(nn.Module):
    def __init__(self, feat_dim, hidden_dim, num_layers, output_dim, dropout, bn=False, ln=False, task_level="node"):
        super(ComplexMultiLayerPerceptron, self).__init__()
        self.real_adj = None
        self.imag_adj = None
        self.query_edges = None

        if num_layers < 2:
            raise ValueError("MLP must have at least two layers!")
        self.num_layers = num_layers

        self.real_fcs = nn.ModuleList()
        self.real_fcs.append(nn.Linear(feat_dim, hidden_dim))
        for _ in range(num_layers - 2):
            self.real_fcs.append(nn.Linear(hidden_dim, hidden_dim))

        self.imag_fcs = nn.ModuleList()
        self.imag_fcs.append(nn.Linear(feat_dim, hidden_dim))
        for _ in range(num_layers - 2):
            self.imag_fcs.append(nn.Linear(hidden_dim, hidden_dim))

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
        self.comrelu = ComReLU()
        if task_level == "node":
            self.one_dim_conv = nn.Linear(hidden_dim * 2, output_dim)
        else:
            self.real_imag_linear = nn.Linear(hidden_dim * 4, output_dim)
        self.reset_parameters()

    def reset_parameters(self):
        gain = nn.init.calculate_gain("relu")
        for fc in self.real_fcs:
            nn.init.xavier_uniform_(fc.weight, gain=gain)
            nn.init.zeros_(fc.bias)

        for fc in self.imag_fcs:
            nn.init.xavier_uniform_(fc.weight, gain=gain)
            nn.init.zeros_(fc.bias)

    def forward(self, real_feature, imag_feature):
        for i in range(self.num_layers - 1):
            real_feature = self.real_fcs[i](real_feature)
            imag_feature = self.imag_fcs[i](imag_feature)
            if self.bn is True or self.ln is True:
                real_feature = self.norms[i](real_feature)
                imag_feature = self.norms[i](imag_feature)
            real_feature, imag_feature = self.comrelu(real_feature, imag_feature)
            real_feature = self.dropout(real_feature)
            imag_feature = self.dropout(imag_feature)

        real_x = real_feature
        imag_x = imag_feature
        if self.query_edges is None:
            x = torch.cat((real_x, imag_x), dim=-1)
            x = self.one_dim_conv(x)
            return x
        else:
            x = torch.cat((real_x[self.query_edges[:, 0]], real_x[self.query_edges[:, 1]], imag_x[self.query_edges[:, 0]], imag_x[self.query_edges[:, 1]]), dim=-1)
            x = self.real_imag_linear(x)
            return x


class ComplexResMultiLayerPerceptron(nn.Module):
    def __init__(self, feat_dim, hidden_dim, num_layers, output_dim, dropout=0.8, bn=False, ln=False, task_level="node"):
        super(ComplexResMultiLayerPerceptron, self).__init__()
        self.real_adj = None
        self.imag_adj = None
        self.query_edges = None

        if num_layers < 2:
            raise ValueError("ResMLP must have at least two layers!")
        self.num_layers = num_layers

        self.real_fcs = nn.ModuleList()
        self.real_fcs.append(nn.Linear(feat_dim, hidden_dim))
        for _ in range(num_layers - 2):
            self.real_fcs.append(nn.Linear(hidden_dim, hidden_dim))

        self.imag_fcs = nn.ModuleList()
        self.imag_fcs.append(nn.Linear(feat_dim, hidden_dim))
        for _ in range(num_layers - 2):
            self.imag_fcs.append(nn.Linear(hidden_dim, hidden_dim))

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
        self.comrelu = ComReLU()
        # self.one_dim_conv = nn.Conv1d(2*hidden_dim, output_dim, kernel_size=1)
        if task_level == "node":
            self.one_dim_conv = nn.Linear(hidden_dim * 2, output_dim)
        else:
            self.real_imag_linear = nn.Linear(hidden_dim * 4, output_dim)

    def forward(self, real_feature, imag_feature):
        real_feature = self.dropout(real_feature)
        imag_feature = self.dropout(imag_feature)

        real_feature = self.real_fcs[0](real_feature)
        imag_feature = self.imag_fcs[0](imag_feature)

        if self.bn is True:
            real_feature = self.norms[0](real_feature)
            imag_feature = self.norms[0](imag_feature)
        real_feature, imag_feature = self.comrelu(real_feature, imag_feature)
        real_residual = real_feature
        imag_residual = imag_feature

        for i in range(1, self.num_layers - 1):
            real_feature = self.dropout(real_feature)
            imag_feature = self.dropout(imag_feature)
            real_feature = self.real_fcs[i](real_feature)
            imag_feature = self.imag_fcs[i](imag_feature)
            if self.bn is True:
                real_feature = self.norms[i](real_feature)
                imag_feature = self.norms[i](imag_feature)
            real_feature_, imag_feature_ = self.comrelu(real_feature, imag_feature)
            real_feature = real_feature_ + real_residual
            imag_feature = imag_feature_ + imag_residual
            real_residual = real_feature_
            imag_residual = imag_feature_
        real_feature = self.dropout(real_feature)
        imag_feature = self.dropout(imag_feature)
        real_x = real_feature
        imag_x = imag_feature

        if  self.query_edges == None:
            x = torch.cat((real_x, imag_x), dim=-1)
            x = self.one_dim_conv(x)
            return x
        else:
            x = torch.cat((real_x[self.query_edges[:, 0]], real_x[self.query_edges[:, 1]], imag_x[self.query_edges[:, 0]], imag_x[self.query_edges[:, 1]]), dim=-1)
            x = self.real_imag_linear(x)
            return x


class ComplexTensor2LayerGraphConvolution(nn.Module):
    def __init__(self, q, feat_dim, hidden_dim, output_dim, dropout, task_level):
        super(ComplexTensor2LayerGraphConvolution, self).__init__()
        self.real_adj = None
        self.imag_adj = None
        self.query_edges = None
        self.q = q
        self.dropout = nn.Dropout(dropout)
        self.r_gteu = RGTEU()

        if q == 0 or q == 0.25:
            self.com_fc_linear = nn.Linear(feat_dim, hidden_dim)
        else:
            self.com_fc_weight = nn.Parameter(torch.complex(torch.FloatTensor(feat_dim, hidden_dim), torch.FloatTensor(feat_dim, hidden_dim)))
            self.reset_parameters()
        self.linear = nn.Linear(hidden_dim, hidden_dim)

        if task_level == "node":
            self.node_linear = nn.Linear(hidden_dim, output_dim)
        else:
            self.edge_linear = nn.Linear(hidden_dim*2, output_dim)

    def reset_parameters(self):
        complex_kaiming_uniform_(self.com_fc_weight)

    def forward(self, processed_feature):
        if self.q == 0 or self.q == 0.25:
            x = self.com_fc_linear(processed_feature)
        else:
            x = torch.mm(processed_feature, self.com_fc_weight)
        x = self.r_gteu(x)
        x = self.dropout(x)
        x = self.linear(x)
        x = self.r_gteu(x)
        x = self.dropout(x)
        if self.query_edges is None:
            x = self.node_linear(x)
            return x
        else:
            x = torch.cat((x[self.query_edges[:, 0]], x[self.query_edges[:, 1]]), dim=-1)
            x = self.edge_linear(x)
            return x


class Complex2LayerGraphConvolution(nn.Module):
    def __init__(self, feat_dim, hidden_dim, output_dim, dropout, task_level):
        super(Complex2LayerGraphConvolution, self).__init__()
        self.real_adj = None
        self.imag_adj = None
        self.query_edges = None

        self.comrelu = ComReLU()
        self.dropout = nn.Dropout(dropout)
        self.real_imag_prop_fc1 = nn.Linear(feat_dim, hidden_dim)
        self.real_imag_prop_fc2 = nn.Linear(hidden_dim, hidden_dim)
        if task_level == "node":
            self.one_dim_conv = nn.Linear(hidden_dim*2, output_dim)
        else:
            self.real_imag_linear = nn.Linear(hidden_dim*4, output_dim)

    def forward(self, real_feature, imag_feature):
        real_real_x_prop, imag_imag_x_prop = torch.mm(self.real_adj, real_feature), torch.mm(self.imag_adj, imag_feature)
        imag_real_x_prop, real_imag_x_prop = torch.mm(self.imag_adj, real_feature), torch.mm(self.real_adj, imag_feature)

        real_real_x = self.real_imag_prop_fc1(real_real_x_prop)
        imag_imag_x = self.real_imag_prop_fc1(imag_imag_x_prop)
        imag_real_x = self.real_imag_prop_fc1(imag_real_x_prop)
        real_imag_x = self.real_imag_prop_fc1(real_imag_x_prop)

        layer1_out_real = real_real_x - imag_imag_x
        layer1_out_imag = imag_real_x + real_imag_x
        layer1_out_real, layer1_out_imag = self.comrelu(layer1_out_real, layer1_out_imag)
        layer1_out_real, layer1_out_imag = self.dropout(layer1_out_real), self.dropout(layer1_out_imag)

        real_real_x_prop, imag_imag_x_prop = torch.mm(self.real_adj, layer1_out_real), torch.mm(self.imag_adj, layer1_out_imag)
        imag_real_x_prop, real_imag_x_prop = torch.mm(self.imag_adj, layer1_out_real), torch.mm(self.real_adj, layer1_out_imag)

        real_real_x = self.real_imag_prop_fc2(real_real_x_prop)
        imag_imag_x = self.real_imag_prop_fc2(imag_imag_x_prop)
        imag_real_x = self.real_imag_prop_fc2(imag_real_x_prop)
        real_imag_x = self.real_imag_prop_fc2(real_imag_x_prop)

        layer2_out_real = real_real_x - imag_imag_x
        layer2_out_imag = imag_real_x + real_imag_x
        real_x, imag_x = self.comrelu(layer2_out_real, layer2_out_imag)
        real_x, imag_x = self.dropout(real_x), self.dropout(imag_x)

        if self.query_edges is None:
            x = torch.cat((real_x, imag_x), dim=-1)
            x = self.one_dim_conv(x)
            return x
        else:
            x = torch.cat((real_x[self.query_edges[:, 0]], real_x[self.query_edges[:, 1]], imag_x[self.query_edges[:, 0]], imag_x[self.query_edges[:, 1]]), dim=-1)
            x = self.real_imag_linear(x)
            return x
