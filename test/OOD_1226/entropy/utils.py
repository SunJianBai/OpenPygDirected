import numpy as np

from sklearn.cluster import SpectralClustering


def get_one_dim_structural_info(adj):
    d_in = np.sum(adj, axis=0, dtype=float)
    m = np.sum(adj)
    d_in_norm = d_in / m
    
    entropy = -np.sum(d_in_norm * np.log2(d_in_norm))
    
    return entropy


def get_two_dim_structural_info(adj, labels):
    d_in = np.sum(adj, axis=0, dtype=float)
    m = np.sum(adj)

    L = len(set(labels))

    entropy = 0.0
    for label in range(0, L):
        mask_list = [e == label for e in labels]
        vol_V_j = np.sum(d_in, where=mask_list)
        j = np.where(mask_list)[0]  # 获取第j个划分的节点索引
        reversed_mask_list = [not i for i in mask_list]
        g_j = np.sum(adj, where=np.outer(reversed_mask_list, mask_list))
        
        entropy += -np.sum((d_in[j] / vol_V_j) * np.log2(d_in[j] / vol_V_j)) * vol_V_j / m  
        entropy += -np.sum(g_j / m * np.log2(vol_V_j / m))

    return entropy


def get_spectral_clustering(adj,k):
    # adj是邻接矩阵，k是分几类
    spectral_clustering = SpectralClustering(n_clusters=k, affinity='precomputed')
    labels = spectral_clustering.fit_predict(adj)
    return labels


adj = np.array([[0, 1, 0, 1],
                [1, 0, 1, 0],
                [0, 1, 0, 1],
                [1, 0, 1, 0]])
labels = [1, 0, 1, 2]

two_dim_structural_info = get_two_dim_structural_info(adj, labels)
print("two_dim_structural_info:", two_dim_structural_info)

