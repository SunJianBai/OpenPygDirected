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


class Chameleonfilterdir(InMemoryDataset):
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
        self.url = 'https://github.com/seijimaekawa/A2DUG/blob/main/dataset/chameleon_filtered_directed.npz'
        self.root = osp.join(root, 'chameleonfilterdir')
        super(Chameleonfilterdir, self).__init__(self.root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])
        # print(self.data)
        # print(self.slices)

    @property
    def raw_file_names(self):
        return 'chameleon_filtered_directed.npz'

    @property
    def processed_file_names(self):
        return 'chameleonfilterdir.pt'
    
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
        x = torch.tensor(loader['node_features'], dtype=torch.float32)
        y = torch.tensor(loader['node_labels'], dtype=torch.long)
        edge_index = torch.tensor(loader['edges'], dtype=torch.long).t()
        edge_weight = torch.ones(edge_index.size(1))
        num_nodes = x.shape[0]
        adj = SparseTensor(row=edge_index[0], col=edge_index[1], value=edge_weight, sparse_sizes=(num_nodes, num_nodes))
        val_masks = torch.tensor(loader['val_masks']).t().contiguous()
        train_masks = torch.tensor(loader['train_masks']).t().contiguous()
        test_masks = torch.tensor(loader['test_masks']).t().contiguous()
        isSplit = True
        data = Data(x=x, y=y, edge_index=edge_index, edge_weight=edge_weight, adj=adj, num_nodes = num_nodes, isSplit=isSplit, train_masks = train_masks, val_masks = val_masks, test_masks = test_masks)

        if self.pre_transform is not None:
            data = self.pre_transform(data)
        torch.save(self.collate([data]), self.processed_paths[0])




if __name__ == "__main__":
    dataset_path = osp.join(osp.dirname(osp.realpath(__file__)),'..', 'dataset')
    # dataset = DagDataset(args, 'ogbg_code2', dataset_path)
    data = Chameleonfilterdir(root = dataset_path )
    print(data)