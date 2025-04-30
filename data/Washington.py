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
class Washington(InMemoryDataset):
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
        self.url = 'https://github.com/hazdzz/mgc_v2/tree/main/data/washington'
        self.root = osp.join(root, 'washington')
        super(Washington, self).__init__(self.root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])
        # print(self.data)
        # print(self.slices)

    @property
    def raw_file_names(self):
        return ['adj.npz', 'features.npz', 'labels.csv', 'idx_test.csv', 'idx_train.csv', 'idx_valid.csv']

    @property
    def processed_file_names(self):
        return 'washington.pt'
    
    @property
    def raw_file_paths(self):
        return [osp.join(self.raw_dir, f) for f in self.raw_file_names]

    def download(self):
        file_path = self.raw_file_paths[0]
        if os.path.exists(file_path):
            print(f"File {file_path} already exists. Skipping download.")
            return
        print(f"Downloading Coraml dataset from {self.url} to {file_path}")
        download_to(self.url, file_path) 
    # def download(self):
    #     for name in self.raw_file_names:
    #         download_url('{}/{}'.format(self.url, name), self.raw_dir)
        # for name in self.raw_file_names:
        #     download_url('{}/{}'.format(self.url, name), self.raw_dir)

    def process(self):
        
        loader = np.load(self.raw_file_paths[1], allow_pickle=True) 
        indices = loader['indices']
        indptr = loader['indptr']
        shape = loader['shape']
        data = loader['data']
        x = sp.csc_matrix((data, indices, indptr), shape=shape).tocoo() 
        row = x.row
        col =x.col
        i = torch.LongTensor(np.vstack((row,col)))
        v = torch.FloatTensor(x.data)
        shape = x.shape
        x = torch.sparse_coo_tensor(i,v,torch.Size(shape))
        loader = np.load(self.raw_file_paths[0], allow_pickle=True) 
        indices = loader['indices']
        indptr = loader['indptr']
        shape = loader['shape']
        data = loader['data'] 
        adj = sp.csc_matrix((data, indices, indptr), shape=shape).tocoo()
        row = adj.row
        col =adj.col
        i = torch.LongTensor(np.vstack((row,col)))
        v = torch.FloatTensor(adj.data)
        edge_index = i
        edge_weight = v
        shape = adj.shape
        adj = torch.sparse_coo_tensor(i,v,torch.Size(shape)) 
        num_nodes = adj.shape[0]
        y = torch.from_numpy(np.loadtxt(self.raw_file_paths[2], delimiter=",")).to(torch.long)
        isSplit = True
        train_idx = torch.from_numpy(np.loadtxt(self.raw_file_paths[3], delimiter=",")).to(torch.long)
        val_idx = torch.from_numpy(np.loadtxt(self.raw_file_paths[4], delimiter=",")).to(torch.long)
        test_idx = torch.from_numpy(np.loadtxt(self.raw_file_paths[5], delimiter=",")).to(torch.long)
        data = Data(x=x, edge_index=edge_index, edge_weight=edge_weight, y=y, num_nodes=num_nodes, isSplit=isSplit, train_idx=train_idx, test_idx=test_idx, val_idx=val_idx)

        if self.pre_transform is not None:
            data = self.pre_transform(data)
        torch.save(self.collate([data]), self.processed_paths[0])


if __name__ == "__main__":
    dataset_path = osp.join(osp.dirname(osp.realpath(__file__)),'..', 'dataset')
    # dataset = DagDataset(args, 'ogbg_code2', dataset_path)
    data = Washington(root = dataset_path )
    print(data)