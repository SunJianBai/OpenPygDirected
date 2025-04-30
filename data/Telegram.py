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

from torch_sparse import SparseTensor
import pandas as pd

class Telegram(InMemoryDataset):
    r"""Data loader for the Telegram data set used in the
    `MagNet: A Neural Network for Directed Graphs. <https://arxiv.org/pdf/2102.11391.pdf>`_ paper.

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
        self.url = "https://github.com/SherylHYX/pytorch_geometric_signed_directed/raw/main/datasets/telegram"
        self.root = osp.join(root, 'telegram')
        super().__init__(self.root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_file_names(self):
        return ["telegram_adj.npz", "telegram_labels.npy"]
    
    @property
    def raw_file_paths(self):
        return [osp.join(self.raw_dir, f) for f in self.raw_file_names]

    @property
    def processed_file_names(self):
        return ["telegram.pt"]

    def download(self):
        for name in self.raw_file_names:
            download_url("{}/{}".format(self.url, name), self.raw_dir)
    

    def process(self):
        adj = sp.load_npz(self.raw_file_paths[0])
        y = np.load(self.raw_file_paths[1])
        rs = np.random.RandomState(seed=0)

        y = torch.from_numpy(y).long()
        adj = sp.csr_matrix(adj).tocoo()
        edge_weight = torch.FloatTensor(adj.data)

        edge_index = np.vstack((adj.row, adj.col))
        edge_index = torch.LongTensor(edge_index)
        
        adj = torch.sparse_coo_tensor(edge_index, edge_weight, torch.Size(adj.shape))
        num_nodes = adj.shape[0]
        features = torch.from_numpy(rs.normal(0, 1.0, (adj.shape[0], 1))).float()
        isSplit = False

        data = Data(x=features, y=y, edge_index=edge_index, edge_weight=edge_weight, adj=adj, num_nodes=num_nodes, isSplit=isSplit )
        if self.pre_transform is not None:
            data = self.pre_transform(data)

        data, slices = self.collate([data])
        torch.save((data, slices), self.processed_paths[0])

if __name__ == "__main__":
    dataset_path = osp.join(osp.dirname(osp.realpath(__file__)),'..', 'dataset')
    # dataset = DagDataset(args, 'ogbg_code2', dataset_path)
    data = Telegram(root = dataset_path )
    print(data)