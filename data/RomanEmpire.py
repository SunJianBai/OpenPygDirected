import os
from typing import Optional, Callable
import json
from itertools import chain
import os.path as osp
import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.data import Data, InMemoryDataset, download_url
from torch_geometric.utils import to_dense_adj
from torch_sparse import SparseTensor
from data.utils import download_to


class RomanEmpire(InMemoryDataset):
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
        self.url = 'https://github.com/yandex-research/heterophilous-graphs/raw/refs/heads/main/data/roman_empire.npz'
        self.root = osp.join(root, 'roman-empire')
        super(RomanEmpire, self).__init__(self.root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])
        # print(self.data)
        # print(self.slices)

    @property
    def raw_file_names(self):
        return 'roman_empire.npz'

    @property
    def processed_file_names(self):
        return 'roman_empire.pt'
    
    @property
    def raw_file_paths(self):
        return [osp.join(self.raw_dir, self.raw_file_names)]

    def download(self):
        file_path = self.raw_file_paths[0]
        if os.path.exists(file_path):
            print(f"File {file_path} already exists. Skipping download.")
            return
        print(f"Downloading roman_empire dataset from {self.url} to {file_path}")
        download_to(self.url, self.raw_dir) 
        # for name in self.raw_file_names:
        #     download_url('{}/{}'.format(self.url, name), self.raw_dir)

    def process(self):
        with np.load(self.raw_file_paths[0], allow_pickle=True) as loader:
            loader = dict(loader)
            # edge_index = torch.tensor((loader['adj_indices'], loader['adj_indptr']), dtype=torch.long)
            # y = torch.tensor(loader.get('labels', []), dtype=torch.long)
            # data = Data(x=x, edge_index=edge_index, y=y)
        x = torch.tensor(loader['node_features'], dtype=torch.float)
        y = torch.tensor(loader['node_labels'], dtype=torch.long)
        num_nodes = x.shape[0]
        edge_index = torch.tensor(loader['edges'], dtype=torch.long).t()
        edge_weight = torch.ones(edge_index.size(1))
        adj = SparseTensor(row=edge_index[0], col=edge_index[1], value=edge_weight, sparse_sizes=(num_nodes, num_nodes))
        train_mask = torch.tensor(loader['train_masks'], dtype=torch.bool).t().contiguous()
        val_mask = torch.tensor(loader['val_masks'], dtype=torch.bool).t().contiguous()
        test_mask = torch.tensor(loader['test_masks'], dtype=torch.bool).t().contiguous() 
        data = Data(x=x, y=y, edge_index=edge_index, edge_weight=edge_weight)
        data.adj = adj
        # data.edge_weight = edge_weight
        data.num_nodes = num_nodes
        data.isSplit = True
        data.train_mask = train_mask
        data.val_mask = val_mask
        data.test_mask = test_mask
        if self.pre_transform is not None:
            data = self.pre_transform(data)
        torch.save(self.collate([data]), self.processed_paths[0])


if __name__ == "__main__":
    dataset_path = osp.join(osp.dirname(osp.realpath(__file__)),'..', 'dataset')
    # dataset = DagDataset(args, 'ogbg_code2', dataset_path)
    data = RomanEmpire(root = dataset_path )
    print(data)