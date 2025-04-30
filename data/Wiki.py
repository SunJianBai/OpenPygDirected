import os
from typing import Optional, Callable
import json
from itertools import chain
import os.path as osp
import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.data import Data, InMemoryDataset, download_url
import scipy.io as sio
from data.utils import coomatrix_to_torch_tensor
from data.utils import download_to
from torch_sparse import SparseTensor
import pandas as pd

class Wiki(InMemoryDataset):
    r"""
    Args:
        root (string): Root directory where the dataset should be saved.
        transform (callable, optional): A function/transform that takes in an
            :obj:`torch_geometric.data.Data` object and returns a transformed
            version. The data object will be transformed before every access.
            (default: :obj:`None`)
        pre_transform (callable, optional): A function/transform that takes in
            an :obj:`torch_geometric.data.Data` object and returns a
            transformed version. The data object will be transformed before
            being saved to disk. (default: :obj:`None`)
    """

    def __init__(self, root: str, transform: Optional[Callable] = None, pre_transform: Optional[Callable] = None):
        self.url = " https://github.com/SherylHYX/DIGRAC_Directed_Clustering/tree/main/data/migration"
        self.root = osp.join(root, 'wiki')
        super().__init__(self.root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_file_names(self):
        return "wiki.npz"
    
    @property
    def raw_file_paths(self):
        return [osp.join(self.raw_dir, self.raw_file_names)]

    @property
    def processed_file_names(self):
        return "wiki.pt"

    def download(self):
        for name in self.raw_file_names:
            download_url("{}/{}".format(self.url, name), self.raw_dir)
    

    def process(self):
        with np.load(self.raw_file_paths[0], allow_pickle=True) as loader:
            loader = dict(loader)
            adj = sp.csr_matrix((loader['adj_data'], loader['adj_indices'],
                    loader['adj_indptr']), shape=loader['adj_shape']).tocoo()                
            row = adj.row
            col = adj.col
            edge_weight = adj.data
            edge_index = np.vstack((row, col))
            adj = torch.sparse_coo_tensor(edge_index, edge_weight, torch.Size(adj.shape)) 
            x = sp.csr_matrix((loader['attr_data'], loader['attr_indices'],
                        loader['attr_indptr']), shape=loader['attr_shape']).tocoo() 
            row = x.row
            col = x.col
            v = x.data
            i = np.vstack((row, col))
            x= torch.sparse_coo_tensor(i, v, torch.Size(x.shape)) 
            y = torch.tensor(loader['labels'], dtype=torch.long)
        num_nodes = x.shape[0]
        isSplit = False
        data = Data(x=x, y=y, edge_index=edge_index, edge_weight=edge_weight, adj=adj, num_nodes=num_nodes, isSplit=isSplit)
        
        if self.pre_transform is not None:
            data = self.pre_transform(data)

        data, slices = self.collate([data])
        torch.save((data, slices), self.processed_paths[0])

if __name__ == "__main__":
    dataset_path = osp.join(osp.dirname(osp.realpath(__file__)),'..', 'dataset')
    # dataset = DagDataset(args, 'ogbg_code2', dataset_path)
    data = Wiki(root = dataset_path )
    print(data)