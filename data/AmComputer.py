import os
from typing import Optional, Callable
import json
from itertools import chain
import os.path as osp
import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.data import Data, InMemoryDataset, download_url
from torch_sparse import SparseTensor

from data.utils import coomatrix_to_torch_tensor
from data.utils import download_to


class AmComputer(InMemoryDataset):
    """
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
        self.url = 'https://github.com/shchur/gnn-benchmark/blob/master/data/npz/amazon_electronics_computers.npz'
        self.root = osp.join(root, 'am_computer')
        super(AmComputer, self).__init__(self.root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])
        # print(self.data)
        # print(self.slices)

    @property
    def raw_file_names(self):
        return 'amazon_electronics_computers.npz'

    @property
    def processed_file_names(self):
        return 'amazon_electronics_computers.pt'
    
    @property
    def raw_file_paths(self):
        return [osp.join(self.raw_dir, self.raw_file_names)]

    def download(self):
        return

    def process(self):
        with np.load(self.raw_file_paths[0], allow_pickle=True) as loader:
            loader = dict(loader)                 
        adj = sp.csr_matrix((loader['adj_data'], loader['adj_indices'], loader['adj_indptr']), shape = loader['adj_shape']).tocoo()
        row = adj.row
        col = adj.col
        edge_index = torch.LongTensor(np.vstack((row,col)))
        edge_weight = torch.FloatTensor(adj.data)
        shape = adj.shape
        adj = torch.sparse_coo_tensor(edge_index, edge_weight, torch.Size(shape))
        x = sp.csr_matrix((loader['attr_data'], loader['attr_indices'], loader['attr_indptr']), shape = loader['attr_shape']).tocoo()
        row = x.row
        col =x.col
        i = torch.LongTensor(np.vstack((row,col)))
        v = torch.FloatTensor(x.data)
        shape = x.shape
        x = torch.sparse_coo_tensor(i,v,torch.Size(shape))
        isSplit = False
        num_node = x.shape[0]
        y = torch.from_numpy(loader.get('labels')).long()
        num_class = len(np.unique(y))
        data = Data(x=x, y=y, edge_index=edge_index, adj=adj, num_node=num_node, num_class=num_class, isSplit=isSplit)

        if self.pre_transform is not None:
            data = self.pre_transform(data)
        torch.save(self.collate([data]), self.processed_paths[0])


if __name__ == "__main__":
    dataset_path = osp.join(osp.dirname(osp.realpath(__file__)),'..', 'dataset')
    # dataset = DagDataset(args, 'ogbg_code2', dataset_path)
    data = AmComputer(root = dataset_path )
    print(data)