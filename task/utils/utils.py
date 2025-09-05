import math
import numpy as np
import scipy
import torch
from ray import train
from typing import Tuple, Union

import numpy as np
import scipy.sparse as sp
import networkx as nx
from torch import LongTensor
from torch_sparse import SparseTensor

import igraph


def instance2item(var):
    return_var = None
    if isinstance(var, torch.Tensor):
        # 确保Tensor是单元素的，否则.item()会报错
        if var.numel() == 1:
            return_var = var.item()
        else:
            raise ValueError("Tensor must be a single element to convert to float.")   
    elif isinstance(var, float) or isinstance(var, int):
        return_var = var 
    else:
        raise TypeError("Unsupported type. Only float and torch.Tensor are accepted.")
    return return_var
def uniform_metric_report(launch_mode , epochs, best_acc_valid, acc_test_when_best_valid, best_valid_epoch_id, loss_train, loss_valid, loss_test, acc_train, acc_valid,  acc_test, ):
    # launch_mode: 0: 1 run, 1: multi runs, 2: ray tune
    if launch_mode == 2:
        train.report({
            "epochs" : epochs,
            "loss_train": loss_train,
            "loss_valid": loss_valid,
            "loss_test": loss_test,
            "acc_train": acc_train,
            "acc_valid": acc_valid,            
            "acc_test": acc_test,
            "best_acc_valid": best_acc_valid,
            "acc_test_when_best_valid":acc_test_when_best_valid,
            "best_valid_epoch_id": best_valid_epoch_id
            }) 
    else:
        print("cur epochs:  ",'Epoch: {:04d}'.format(epochs) ) 
        print("loss: ",'loss_train: {:.6f}'.format(loss_train),'loss_valid: {:.6f}'.format(loss_valid), 'loss_test: {:.6f}'.format(loss_test))
        print("acc", 'acc_valid: {:.6f}'.format(acc_valid), 'acc_test: {:.6f}'.format(acc_test))

def meta_graph_generation(F_style='cyclic', K=4, eta=0.05, ambient=False, fill_val=0.5):
    if eta == 0:
        eta = -1
    F = np.eye(K) * 0.5
    # path
    if F_style == 'path':
        for i in range(K-1):
            j = i + 1
            F[i, j] = 1 - eta
            F[j, i] = 1 - F[i, j]
    # cyclic structure
    elif F_style == 'cyclic':
        if K > 2:
            if ambient:
                for i in range(K-1):
                    j = (i + 1) % (K-1)
                    F[i, j] = 1 - eta
                    F[j, i] = 1 - F[i, j]
            else:
                for i in range(K):
                    j = (i + 1) % K
                    F[i, j] = 1 - eta
                    F[j, i] = 1 - F[i, j]
        else:
            if ambient:
                F = np.array([[0.5, 0.5], [0.5, 0.5]])
            else:
                F = np.array([[0.5, 1-eta], [eta, 0.5]])
    # cyclic structure but with reverse directions
    elif F_style == 'cyclic_reverse':
        if K > 2:
            if ambient:
                for i in range(K-1):
                    j = (i + 1) % (K-1)
                    F[i, j] = eta
                    F[j, i] = 1 - F[i, j]
            else:
                for i in range(K):
                    j = (i + 1) % K
                    F[i, j] = eta
                    F[j, i] = 1 - F[i, j]
        else:
            if ambient:
                F = np.array([[0.5, 0.5], [0.5, 0.5]])
            else:
                F = np.array([[0.5, eta], [1-eta, 0.5]])
    # complete meta-graph structure
    elif F_style == 'complete':
        if K > 2:
            for i in range(K-1):
                for j in range(i+1, K):
                    direction = np.random.randint(
                        2, size=1)  # random direction
                    F[i, j] = direction * (1 - eta) + (1-direction) * eta
                    F[j, i] = 1 - F[i, j]
        else:
            F = np.array([[0.5, 1-eta], [eta, 0.5]])
    # core-periphery L shape meta-graph structure
    elif F_style == 'L':
        if K < 3:
            raise Exception("Sorry, L shape requires K at least 3!")
        p1 = 1 - eta
        p2 = eta
        if ambient:
            if K < 4:
                raise Exception(
                    "Sorry, L shape with ambient nodes requires K at least 4!")
            F = np.ones([K, K])*p2
            F[:-2, 1] = p1
            F[-3, 1:] = p1
        else:
            F = np.ones([K, K])*p2
            F[:-1, 1] = p1
            F[-2, 1:] = p1
    elif F_style == 'star':
        if K < 3:
            raise Exception("Sorry, star shape requires K at least 3!")
        if ambient and K < 4:
            raise Exception(
                "Sorry, star shape with ambient nodes requires K at least 4!")
        center_ind = math.floor((K-1)/2)
        F[center_ind, ::2] = eta  # only even indices
        F[center_ind, 1::2] = 1-eta  # only odd indices
        F[::2, center_ind] = 1-eta
        F[1::2, center_ind] = eta
    elif F_style == 'multipartite':
        if K < 3:
            raise Exception("Sorry, multipartite shape requires K at least 3!")
        if ambient:
            if K < 4:
                raise Exception(
                    "Sorry, multipartite shape with ambient nodes requires K at least 4!")
            G1_ind = math.ceil((K-1)/9)
            G2_ind = math.ceil((K-1)*3/9)+G1_ind
        else:
            G1_ind = math.ceil(K/9)
            G2_ind = math.ceil(K*3/9)+G1_ind
        F[:G1_ind, G1_ind:G2_ind] = eta
        F[G1_ind:G2_ind, G2_ind:] = eta
        F[G2_ind:, G1_ind:G2_ind] = 1-eta
        F[G1_ind:G2_ind, :G1_ind] = 1-eta
    elif F_style == 'center':
        center_ind = math.floor((K-1)/2)
        F[center_ind] = eta
        F[:, center_ind] = 1-eta
        F[center_ind, center_ind] = 0.5
    else:
        raise Exception("Sorry, please give correct F style string!")
    if ambient:
        F[-1, :] = 0
        F[:, -1] = 0
    F[F == 0] = fill_val
    F[F == -1] = 0
    F[F == 2] = 1
    return F

def scipy_sparse_to_torch_sparse(A):
    A = sp.csr_matrix(A)
    return torch.sparse_coo_tensor(torch.LongTensor(A.nonzero()), torch.FloatTensor(A.data), A.shape)


def extract_network(A: sp.spmatrix, labels: Union[np.array, LongTensor, list, None]=None, lowest_degree: int=2, max_iter=10) -> Tuple[sp.spmatrix, np.array]:
    """Find the largest connected component and iteratively only include nodes with degree at least lowest_degree, 
    for at most max_iter iterations, from the
    `DIGRAC: Digraph Clustering Based on Flow Imbalance" <https://arxiv.org/pdf/2106.05194.pdf>`_ paper.
    Args:
        A: (scipy sparse matrix) Adjacency matrix.
        labels: (numpy array or torch.LongTensor, optional) Node labels, default None.
        lowest_degree: (int, optional) The lowest degree for the output network, default 2.
        max_iter: (int, optional) The maximum number of iterations.
    Returns:
        A: (scipy sparse matrix) Adjacency matrix after fixing degrees and obtaining a connected netework.
        labels: (numpy array) Node labels after fixing degrees and obtaining a connected netework.
    """
    G = nx.from_scipy_sparse_matrix(A, create_using=nx.DiGraph)
    largest_cc = max(nx.weakly_connected_components(G))
    A_new = A[list(largest_cc)][:, list(largest_cc)]
    labels_new = None
    if labels is not None:
        labels_new = labels[list(largest_cc)]
    G0 = nx.from_scipy_sparse_matrix(A_new, create_using=nx.DiGraph)
    flag = True
    iter_num = 0
    keep = []
    while flag and iter_num < max_iter:
        while flag and iter_num < max_iter:
            iter_num += 1
            remove = [node for node, degree in dict(
                G0.degree()).items() if degree < lowest_degree]
            keep = np.array([node for node, degree in dict(
                G0.degree()).items() if degree >= lowest_degree])
            if len(keep):
                if len(remove):
                    G0.remove_nodes_from(remove)
                else:
                    flag = False
            else:
                lowest_degree -= 1
                print('Nothing to keep, reducing lowest_degree by one to be {}!'.format(lowest_degree))
                G0 = nx.from_scipy_sparse_matrix(A_new, create_using=nx.DiGraph)
                break
            
    A_new = A[keep][:, keep]
    if labels is not None:
        labels_new = labels[keep]
    return A_new, labels_new

def normalize_adj(adj: sp.spmatrix):
    """对稀疏邻接矩阵进行对称归一化"""
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1)).flatten()
    d_inv_sqrt = np.power(rowsum + 1e-10, -0.5)
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    D_inv_sqrt = sp.diags(d_inv_sqrt)
    return D_inv_sqrt.dot(adj).dot(D_inv_sqrt)


def compute_chebyshev_laplacians(adj: sp.spmatrix, K: int):
    """给定 scipy 格式的邻接矩阵，计算 Chebyshev 多项式展开下的拉普拉斯"""
    # 拉普拉斯矩阵（对称归一化）
    I = sp.eye(adj.shape[0])
    norm_adj = normalize_adj(adj)
    L = I - norm_adj  # L = I - D^-1/2 A D^-1/2

    # 缩放到 [-1, 1] 区间
    lambda_max = sp.linalg.eigsh(L, k=1, which='LM', return_eigenvectors=False)[0]
    L_tilde = (2.0 / lambda_max) * L - I

    # Chebyshev 多项式展开
    Ls = [sp.eye(adj.shape[0]), L_tilde]
    for k in range(2, K + 1):
        L_next = 2 * L_tilde.dot(Ls[-1]) - Ls[-2]
        Ls.append(L_next)

    # 转成 torch 的稀疏格式
    L_real = [SparseTensor.from_scipy(mat.astype(np.float32)) for mat in Ls]
    L_img = [SparseTensor.from_scipy(sp.csr_matrix(mat.shape)) for mat in Ls]  # imaginary 为全零

    return L_real, L_img



def pyg_data_to_igraph(data):
    x = data.x.squeeze().tolist()
    edge_index = data.edge_index
    g = igraph.Graph(directed=True)
    g.add_vertices(len(x))
    g.vs['type'] = x
    edges = list(zip(edge_index[0].tolist(), edge_index[1].tolist()))
    g.add_edges(edges)
    return g
