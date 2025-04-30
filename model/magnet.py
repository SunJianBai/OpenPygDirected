import torch, math
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pickle as pk
from torch_sparse import SparseTensor

# external files
import numpy as np
import pickle as pk
from scipy import sparse
import torch.optim as optim
from datetime import datetime
import os, time, argparse, csv
from collections import Counter
import torch.nn.functional as F
from torch_sparse import SparseTensor
from sklearn.model_selection import train_test_split
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_geometric.datasets import WebKB, WikipediaNetwork, WikiCS

# internal files
from .utils import *

def process(mul_L_real, mul_L_imag, weight, X_real, X_imag):
    data = torch.spmm(mul_L_real, X_real)
    real = torch.matmul(data, weight) 
    data = -1.0*torch.spmm(mul_L_imag, X_imag)
    real += torch.matmul(data, weight) 
    
    data = torch.spmm(mul_L_imag, X_real)
    imag = torch.matmul(data, weight)
    data = torch.spmm(mul_L_real, X_imag)
    imag += torch.matmul(data, weight)
    return torch.stack([real, imag])


class ChebConv(nn.Module):
    """
    The MagNet convolution operation.

    :param in_c: int, number of input channels.
    :param out_c: int, number of output channels.
    :param K: int, the order of Chebyshev Polynomial.
    :param L_norm_real, L_norm_imag: normalized laplacian of real and imag
    """
    def __init__(self, in_c, out_c, K, L_norm_real, L_norm_imag, bias=True):
        super(ChebConv, self).__init__()

        # 确保 L_norm_real 和 L_norm_imag 是稀疏张量
        self.mul_L_real = [l.to_sparse() if not l.is_sparse else l for l in L_norm_real]
        self.mul_L_imag = [l.to_sparse() if not l.is_sparse else l for l in L_norm_imag]

        self.weight = nn.Parameter(torch.Tensor(K + 1, in_c, out_c))  # [K+1, in_c, out_c]

        stdv = 1. / math.sqrt(self.weight.size(-1))
        self.weight.data.uniform_(-stdv, stdv)

        if bias:
            self.bias = nn.Parameter(torch.Tensor(1, out_c))
            nn.init.zeros_(self.bias)
        else:
            self.register_parameter("bias", None)

    def forward(self, data):
        """
        :param data: tuple of (X_real, X_imag), where:
                     X_real: [N, C], real part of input features.
                     X_imag: [N, C], imaginary part of input features.
        """
        X_real, X_imag = data[0], data[1]

        future = []
        for i in range(len(self.mul_L_real)):  # [K, N, N]
            future.append(torch.jit.fork(process,
                                         self.mul_L_real[i], self.mul_L_imag[i],
                                         self.weight[i], X_real, X_imag))
        result = []
        for i in range(len(self.mul_L_real)):
            result.append(torch.jit.wait(future[i]))
        result = torch.sum(torch.stack(result), dim=0)

        real = result[0]
        imag = result[1]
        return real + self.bias, imag + self.bias



class complex_relu_layer(nn.Module):
    def __init__(self):
        super(complex_relu_layer, self).__init__()

    def complex_relu(self, real, img):
        mask = 1.0 * (real >= 0)
        return mask * real, mask * img

    def forward(self, real, img=None):
        # for torch nn sequential usage
        # in this case, x_real is a tuple of (real, img)
        if img is None:
            img = real[1]
            real = real[0]

        real, img = self.complex_relu(real, img)
        return real, img


class ChebNet(nn.Module):
    def __init__(self, num_filter=2, dropout=0.0):
        """
        :param in_c: int, number of input channels.
        :param L_norm_real, L_norm_imag: normalized laplacian
        """
        super(ChebNet, self).__init__()
        self.dropout = dropout

    def forward(self, real, imag):
        real, imag = self.Chebs((real, imag))
        x = torch.cat((real, imag), dim=-1)

        if self.dropout > 0:
            x = F.dropout(x, self.dropout, training=self.training)

        x = x.unsqueeze(0)
        x = x.permute((0, 2, 1))
        x = self.Conv(x)
        x = F.log_softmax(x, dim=1)
        return x
    
    def preprocess(self, randomseed, data_path, dataset, q, K, device, num_filter=2, activation=False, layer=2):
        if randomseed > 0:
            torch.manual_seed(randomseed)

        load_func = dataset.split('/')[0]
        if load_func == 'webkb':
            load_func = WebKB
        elif load_func == 'WikipediaNetwork':
            load_func = WikipediaNetwork
        elif load_func == 'wikics':
            load_func = WikiCS
        elif load_func == 'cora_ml':
            load_func = citation_datasets
        elif load_func == 'citeseer_npz':
            load_func = citation_datasets
        else:
            load_func = load_syn

                # data_path = '../dataset'   dataset = 'cornell
        _file_ = data_path+dataset+'/data'+str(q)+'_'+str(K)+'_sparse.pk'
        if os.path.isfile(_file_):
            data = pk.load(open(_file_, 'rb')) 
            L = data['L']
            X, label, train_mask, val_mask, test_mask = geometric_dataset_sparse(q, K, 
                        root=data_path+'/'+dataset,
                        dataset = load_func, load_only = True, save_pk = False)
        else:
            X, label, train_mask, val_mask, test_mask, L = geometric_dataset_sparse(q, K, 
                                root=data_path+'/'+dataset,
                                dataset = load_func, load_only = False, save_pk = True)
  
        # normalize label, the minimum should be 0 as class index
        _label_ = label - np.amin(label)
        self.cluster_dim = np.amax(_label_)+1

        # convert dense laplacian to sparse matrix
        self.L_img = []
        self.L_real = []
        for i in range(len(L)):
            self.L_img.append(sparse_mx_to_torch_sparse_tensor(L[i].imag).to(device) )
            self.L_real.append(sparse_mx_to_torch_sparse_tensor(L[i].real).to(device) )

        label = torch.from_numpy(_label_[np.newaxis]).to(device)
        self.X_img  = torch.FloatTensor(X).to(device)
        self.X_real = torch.FloatTensor(X).to(device)
        criterion = nn.NLLLoss()

        splits = train_mask.shape[1]
        if len(test_mask.shape) == 1:
            #data.test_mask = test_mask.unsqueeze(1).repeat(1, splits)
            test_mask = np.repeat(test_mask[:,np.newaxis], splits, 1)
            
                # 构建 Chebyshev 卷积层
        chebs = [ChebConv(in_c=self.X_real.size(-1), out_c=num_filter, K=K, L_norm_real=self.L_real, L_norm_imag=self.L_imag)]
        if activation:
            chebs.append(complex_relu_layer())

        for i in range(1, layer):
            chebs.append(ChebConv(in_c=num_filter, out_c=num_filter, K=K, L_norm_real=self.L_real, L_norm_imag=self.L_imag))
            if activation:
                chebs.append(complex_relu_layer())

        self.Chebs = torch.nn.Sequential(*chebs)
        
        label_dim = self.cluster_dim
        last_dim = 2  # 实部和虚部
        self.Conv = nn.Conv1d(num_filter * last_dim, label_dim, kernel_size=1)