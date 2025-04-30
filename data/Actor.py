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

class Actor(InMemoryDataset):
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
        self.url = ''
        self.root = osp.join(root, 'actor')
        super(Actor, self).__init__(self.root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])
        # print(self.data)
        # print(self.slices)

    @property
    def raw_file_names(self):
        return 'actor.npz'

    @property
    def processed_file_names(self):
        return 'actor.pt'
    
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

        with np.load(self.raw_file_paths[0], allow_pickle=True) as loader:
            loader = dict(loader)
            x = torch.tensor(loader['node_features'], dtype=torch.float)
            edge_index = torch.tensor(loader['edges'],dtype=torch.int64).t().contiguous()
            y = torch.tensor(loader['node_labels'], dtype=torch.int64)
            train_masks = torch.tensor(loader['train_masks']).t()
            val_masks = torch.tensor(loader['val_masks']).t()
            test_masks = torch.tensor(loader['test_masks']).t()
        isSplit = True
        num_node = x.shape[0]
        num_class = len(np.unique(y))
        adj = SparseTensor(row=edge_index[0], col=edge_index[1], value=torch.ones(edge_index.size(1)), sparse_sizes=(num_node, num_node))
        data = Data(x=x, y=y, edge_index=edge_index, adj=adj, num_node=num_node, num_class=num_class, isSplit=isSplit, train_masks=train_masks, val_masks=val_masks, test_masks=test_masks)
        if self.pre_transform is not None:
            data = self.pre_transform(data)
        torch.save(self.collate([data]), self.processed_paths[0])



if __name__ == "__main__":
    dataset_path = osp.join(osp.dirname(osp.realpath(__file__)),'..', 'dataset')
    # dataset = DagDataset(args, 'ogbg_code2', dataset_path)
    data = Actor(root = dataset_path )
    print(data)