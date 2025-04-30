from typing import Optional, Union
import numpy as np
from sklearn.metrics import adjusted_rand_score, f1_score
import torch
import random
from typing import Optional, Union, Tuple

import scipy.sparse as sp
from texttable import Texttable
import latextable
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.metrics import adjusted_rand_score, accuracy_score, normalized_mutual_info_score



def accuracy(predit, label, return_idx=False):
        if torch is not None and isinstance(label, torch.Tensor):
            label = label.detach().cpu().numpy()

        if torch is not None and isinstance(predit, torch.Tensor):
            predit = predit.detach().cpu().numpy()
        correct = (predit == label)
        if not return_idx:
            return (correct.sum() / len(label) * 100.0).item()
        else:
            return (correct.sum() / len(label) * 100.0).item(), np.where(correct.cpu()==1)

# def f1(predit, label, return_idx=False):
#         if torch is not None and isinstance(label, torch.Tensor):
#             label = label.detach().cpu().numpy()

#         if torch is not None and isinstance(predit, torch.Tensor):
#             predit = predit.detach().cpu().numpy()
        
            
def macro_f1(predit, label):
        if torch is not None and isinstance(label, torch.Tensor):
            label = label.detach().cpu().numpy()

        if torch is not None and isinstance(predit, torch.Tensor):
            predit = predit.detach().cpu().numpy()
            
        return f1_score(label, predit, average='macro') * 100.0

def micro_f1(predit, label):
        if torch is not None and isinstance(label, torch.Tensor):
            label = label.detach().cpu().numpy()

        if torch is not None and isinstance(predit, torch.Tensor):
            predit = predit.detach().cpu().numpy()
            
        return f1_score(label, predit, average='micro') * 100.0
    

#digrac
def directed_modularity(A, labels):
    w = A.sum()
    K = int(labels.max() - labels.min() + 1)
    Q = 0
    for k in range(K):
        w_kk_norm = A[labels==k][:,labels==k].sum()/w
        w_k_in_norm = A[labels!=k][:,labels==k].sum()/w
        w_k_out_norm = A[labels==k][:,labels!=k].sum()/w
        Q += w_kk_norm - w_k_in_norm * w_k_out_norm
    return Q


def clustering_evaluation(A, pred, labels):
    dir_mod = directed_modularity(A, pred)
    if labels[0] != -1:      
        ARI = adjusted_rand_score(pred, labels)
        nmi = normalized_mutual_info_score(pred, labels)
        acc = accuracy_score(pred, labels)
    else:
        ARI = np.nan
        nmi = np.nan
        acc = np.nan
    return dir_mod, ARI, nmi, acc

class Prob_Imbalance_Loss(torch.nn.Module):
    r"""An implementation of the probablistic imbalance loss function.
    Args:
        F (int or NumPy array, optional): Number of pairwise imbalance socres to consider, or the meta-graph adjacency matrix.
    """

    def __init__(self, F: Optional[Union[int, np.ndarray]] = None):
        super(Prob_Imbalance_Loss, self).__init__()
        if isinstance(F, int):
            self.sel = F
        elif F is not None:
            K = F.shape[0]
            self.sel = 0
            for i in range(K-1):
                for j in range(i+1, K):
                    if (F[i, j] + F[j, i]) > 0:
                        self.sel += 1

    def forward(self, P: torch.FloatTensor, A: Union[torch.FloatTensor, torch.sparse_coo_tensor], 
    K: int, normalization: str = 'vol_sum', threshold: str = 'sort') -> torch.FloatTensor:
        """Making a forward pass of the probablistic imbalance loss function.
        Args:
            prob: (PyTorch FloatTensor) Prediction probability matrix made by the model
            A: (PyTorch FloatTensor, can be sparse) Adjacency matrix A
            K: (int) Number of clusters
            normalization: (str, optional) normalization method:
                'vol_sum': Normalized by the sum of volumes, the default choice.
                'vol_max': Normalized by the maximum of volumes.            
                'vol_min': Normalized by the minimum of volumes.   
                'plain': No normalization, just CI.   
            threshold: (str, optional) normalization method:
                'sort': Picking the top beta imbalnace values, the default choice.
                'std': Picking only the terms 3 standard deviation away from null hypothesis.             
                'naive': No thresholding, suming up all K*(K-1)/2 terms of imbalance values.  
        Returns:
            loss value, roughly in [0,1].
        """
        assert normalization in ['vol_sum', 'vol_min', 'vol_max',
                                 'plain'], 'Please input the correct normalization method name!'
        assert threshold in [
            'sort', 'std', 'naive'], 'Please input the correct threshold method name!'

        device = A.device
        # avoid zero volumn to be denominator
        epsilon = torch.FloatTensor([1e-10]).to(device)
        # first calculate the probabilitis volumns for each cluster
        vol = torch.zeros(K).to(device)
        # 检查 num_clusters 是否与 labels 的实际类别数量一致
        assert K <= P.shape[1], f"num_clusters (K={K}) exceeds the second dimension of P (size={P.shape[1]})"
        for k in range(K):
            vol[k] = torch.sum(torch.matmul(
                A + torch.transpose(A, 0, 1), P[:, k:k+1]))
        second_max_vol = torch.topk(vol, 2).values[1] + epsilon
        result = torch.zeros(1).to(device)
        imbalance = []
        if threshold == 'std':
            imbalance_std = []
        for k in range(K-1):
            for l in range(k+1, K):
                # 确保索引操作不会超出范围
                assert k < P.shape[1] and l < P.shape[1], f"Index out of bounds: k={k}, l={l}, P.shape={P.shape}"
                w_kl = torch.matmul(P[:, k], torch.matmul(A, P[:, l]))
                w_lk = torch.matmul(P[:, l], torch.matmul(A, P[:, k]))
                if (w_kl-w_lk).item() != 0:
                    if threshold != 'std' or np.power((w_kl-w_lk).item(), 2)-9*(w_kl+w_lk).item() > 0:
                        if normalization == 'vol_sum':
                            curr = torch.abs(w_kl-w_lk) / \
                                (vol[k] + vol[l] + epsilon) * 2
                        elif normalization == 'vol_min':
                            curr = torch.abs(
                                w_kl-w_lk)/(w_kl + w_lk)*torch.min(vol[k], vol[l])/second_max_vol
                        elif normalization == 'vol_max':
                            curr = torch.abs(
                                w_kl-w_lk)/(torch.max(vol[k], vol[l]) + epsilon)
                        elif normalization == 'plain':
                            curr = torch.abs(w_kl-w_lk)/(w_kl + w_lk + epsilon)
                        imbalance.append(curr)
                    else:  # below-threshold values in the 'std' thresholding scheme
                        if normalization == 'vol_sum':
                            curr = torch.abs(w_kl-w_lk) / \
                                (vol[k] + vol[l] + epsilon) * 2
                        elif normalization == 'vol_min':
                            curr = torch.abs(
                                w_kl-w_lk)/(w_kl + w_lk)*torch.min(vol[k], vol[l])/second_max_vol
                        elif normalization == 'vol_max':
                            curr = torch.abs(
                                w_kl-w_lk)/(torch.max(vol[k], vol[l]) + epsilon)
                        elif normalization == 'plain':
                            curr = torch.abs(w_kl-w_lk)/(w_kl + w_lk + epsilon)
                        imbalance_std.append(curr)
        imbalance_values = [curr.item() for curr in imbalance]
        if threshold == 'sort':
            # descending order
            ind_sorted = np.argsort(-np.array(imbalance_values))
            for ind in ind_sorted[:int(self.sel)]:
                result += imbalance[ind]
            # take negation to be minimized
            return torch.ones(1, requires_grad=True).to(device) - result/self.sel
        elif len(imbalance) > 0:
            return torch.ones(1, requires_grad=True).to(device) - torch.mean(torch.FloatTensor(imbalance))
        elif threshold == 'std':  # sel is 0, then disregard thresholding
            return torch.ones(1, requires_grad=True).to(device) - torch.mean(torch.FloatTensor(imbalance_std))
        else:  # nothing has positive imbalance
            return torch.ones(1, requires_grad=True).to(device)

def clustering_evaluation(A, pred, labels):
    dir_mod = directed_modularity(A, pred)
    if labels[0] != -1:      
        ARI = adjusted_rand_score(pred, labels)
        nmi = normalized_mutual_info_score(pred, labels)
        acc = accuracy_score(pred, labels)
    else:
        ARI = np.nan
        nmi = np.nan
        acc = np.nan
    return dir_mod, ARI, nmi, acc


def get_imbalance_distribution_and_flow(labels: Union[list, np.array, torch.LongTensor],
                                        num_clusters: int,
                                        A: Union[torch.FloatTensor, torch.sparse_coo_tensor],
                                        F: Union[int, np.ndarray],
                                        normalizations: list = ['vol_sum', 'plain'],
                                        thresholds: list = ['sort', 'std', 'naive']) -> Tuple[list, np.array, np.ndarray]:
    r"""Computes imbalance values, distribution of labels, 
    and predicted meta-graph flow matrix.

    Args:
        labels: (list, np.array, or torch.LongTensor) Predicted labels.
        num_clusters: (int) Number of clusters.
        A: (torch.FloatTensor or torch.sparse_coo_tensor) Adjacency matrix.
        F: (int or  np.ndarray) Number of selections in "sort" flavor or 
            the meta-graph adjacency matrix.
        normalizations: (list) Normalization methods to consider, 
            default is ['vol_sum','plain'].
        thresholds: (list) Thresholding methods to consider, 
            default is ['sort', 'std', 'naive'].

    :rtype: 
        imbalance_list: (list) List of imbalance values from different loss functions.
        labels_distribution: (np.array) Array of distribution of labels.
        flow_mat: (np.ndarray) Predicted meta-graph flow matrix.
        pairwise_imbalance_array: (np.array) Array of pairwise imbalance values from different objective functions,
            with shape (number of normalizations, num_clusters*(num_clusters)/2).
    """
    P = torch.zeros(labels.shape[0], num_clusters).to(A.device)
    loss = Prob_Imbalance_Loss(F)
    for k in range(num_clusters):
        P[labels == k, k] = 1
    labels_distribution = np.array(P.sum(0).to('cpu').numpy(), dtype=int)
    imbalance_list = []
    for threshold in thresholds:
        for normalization in normalizations:
            imbalance_list.append(
                1-loss(P, A, num_clusters, normalization, threshold).item())
    flow_mat = np.ones([num_clusters, num_clusters])*0.5
    for k in range(num_clusters-1):
        for l in range(k+1, num_clusters):
            w_kl = torch.matmul(P[:, k], torch.matmul(A, P[:, l])).item()
            w_lk = torch.matmul(P[:, l], torch.matmul(A, P[:, k])).item()
            if (w_kl + w_lk) > 0:
                flow_mat[k, l] = w_kl/(w_kl + w_lk)
                flow_mat[l, k] = w_lk/(w_kl + w_lk)
    pairwise_imbalance_array = get_pairwise_imbalance(labels=labels,
                                                    num_clusters=num_clusters,
                                                    A=A,
                                                    normalizations=normalizations)
    return imbalance_list, labels_distribution, flow_mat, pairwise_imbalance_array


def get_pairwise_imbalance(labels: Union[list, np.array, torch.LongTensor],
                        num_clusters: int,
                        A: Union[torch.FloatTensor, torch.sparse_coo_tensor],
                        normalizations: list = ['vol_sum', 'vol_min', 'vol_max','plain']) -> np.array:
    r"""Computes pairwise imbalance scores for different normalizations.

    Args:
        labels: (list, np.array, or torch.LongTensor) Predicted labels.
        num_clusters: (int) Number of clusters.
        A: (torch.FloatTensor or torch.sparse_coo_tensor) Adjacency matrix.
        normalizations: (list) Normalization methods to consider, 
            default is ['vol_sum','plain'].

    :rtype: 
        pairwise_imbalance_array: (np.array) Array of pairwise imbalance values from different objective functions,
            with shape (number of normalizations, num_clusters*(num_clusters)/2).
    """
    P = torch.zeros(labels.shape[0], num_clusters).to(A.device)
    for k in range(num_clusters):
        P[labels == k, k] = 1
    pairwise_imbalance_array = np.zeros((len(normalizations), int(num_clusters*(num_clusters-1)/2)))
    for i, normalization in enumerate(normalizations):
        pairwise_imbalance_array[i] = pairwise_imbalance(P, A, num_clusters, normalization)
    return pairwise_imbalance_array


def pairwise_imbalance(P: torch.FloatTensor, A: Union[torch.FloatTensor, torch.sparse_coo_tensor], 
K: int, normalization: str = 'vol_sum') -> list:
    """Probablistic pairwise imbalance score calculation function.
    Args:
        prob: (PyTorch FloatTensor) Prediction probability matrix made by the model
        A: (PyTorch FloatTensor, can be sparse) Adjacency matrix A
        K: (int) Number of clusters
        normalization: (str, optional) normalization method:
            'vol_sum': Normalized by the sum of volumes, the default choice.
            'vol_max': Normalized by the maximum of volumes.            
            'vol_min': Normalized by the minimum of volumes.   
            'plain': No normalization, just CI.

    Returns:
        list of sorted pairwise imbalance scores, each is roughly in [0,1].
    """
    assert normalization in ['vol_sum', 'vol_min', 'vol_max',
                                'plain'], 'Please input the correct normalization method name!'

    device = A.device
    # avoid zero volumn to be denominator
    epsilon = torch.FloatTensor([1e-8]).to(device)
    # first calculate the probabilitis volumns for each cluster
    vol = torch.zeros(K).to(device)
    total_vol = torch.zeros(1).to(device)
    for k in range(K):
        vol[k] = torch.sum(torch.matmul(
            A + torch.transpose(A, 0, 1), P[:, k:k+1]))
        total_vol += vol[k]
    avg_vol = total_vol/K
    imbalance = []
    for k in range(K-1):
        for l in range(k+1, K):
            w_kl = torch.matmul(P[:, k], torch.matmul(A, P[:, l]))
            w_lk = torch.matmul(P[:, l], torch.matmul(A, P[:, k]))
            if (w_kl-w_lk).item():
                if normalization == 'vol_sum':
                    curr = torch.abs(w_kl-w_lk) / \
                        (vol[k] + vol[l] + epsilon) * 2 * K
                elif normalization == 'vol_min':
                    curr = torch.abs(
                        w_kl-w_lk)/(w_kl + w_lk)*torch.min(vol[k], vol[l])/avg_vol
                elif normalization == 'vol_max':
                    curr = torch.abs(
                        w_kl-w_lk)/(torch.max(vol[k], vol[l]) + epsilon) * K
                elif normalization == 'plain':
                    curr = torch.abs(w_kl-w_lk)/(w_kl + w_lk)
            else:
                curr = torch.zeros(1).to(device)
            imbalance.append(curr)
    imbalance_values = [curr.item() for curr in imbalance]
    imbalance_values.sort(reverse=True)
    return imbalance_values