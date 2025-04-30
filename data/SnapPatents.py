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
from data.utils import download_to
from torch_sparse import SparseTensor

class SnapPatents(InMemoryDataset):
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
        self.url = ' https://drive.google.com/file/d/1ldh23TSY1PwXia6dU0MYcpyEgX-w3Hia/view'
        self.root = osp.join(root, 'snap_patents')
        super(SnapPatents, self).__init__(self.root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])
        # print(self.data)
        # print(self.slices)

    @property
    def raw_file_names(self):
        return 'snap_patents.mat'

    @property
    def processed_file_names(self):
        return 'snap_patents.pt'
    
    @property
    def raw_file_paths(self):
        return [osp.join(self.raw_dir, self.raw_file_names)]

    def download(self):
        file_path = self.raw_file_paths[0]
        if os.path.exists(file_path):
            print(f"File {file_path} already exists. Skipping download.")
            return
        print(f"Downloading Coraml dataset from {self.url} to {file_path}")
        download_to(self.url, file_path) 
        # for name in self.raw_file_names:
        #     download_url('{}/{}'.format(self.url, name), self.raw_dir)

    def process(self):

        loader = sio.loadmat(self.raw_file_paths[0])
        loader.keys()
        edge_index = torch.tensor(loader['edge_index'], dtype= torch.long)
        # x = torch.tensor(loader['node_feat'], dtype=torch.float32 )
        x = loader['node_feat'].tocoo()
        row = x.row
        col =x.col
        i = torch.LongTensor(np.vstack((row,col)))
        v = torch.FloatTensor(x.data)
        shape = x.shape
        x = torch.sparse_coo_tensor(i,v,torch.Size(shape))
        y = torch.tensor(loader['years'], dtype= torch.long)
        num_nodes = loader['num_nodes'].item()
        edge_weight = torch.ones(edge_index.size(1))
        adj = SparseTensor(row=edge_index[0], col=edge_index[1], value=edge_weight, sparse_sizes=(num_nodes, num_nodes))
        isSplit = False
        data = Data(x=x, y=y, edge_index=edge_index, edge_weight=edge_weight, adj=adj, num_nodes=num_nodes, isSplit=isSplit)
        if self.pre_transform is not None:
            data = self.pre_transform(data)
        torch.save(self.collate([data]), self.processed_paths[0])






if __name__ == "__main__":
    dataset_path = osp.join(osp.dirname(osp.realpath(__file__)),'..', 'dataset')
    # dataset = DagDataset(args, 'ogbg_code2', dataset_path)
    data = SnapPatents(root = dataset_path )
    print(data)