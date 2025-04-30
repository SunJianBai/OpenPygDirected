import os
from typing import Optional, Callable
import json
from itertools import chain
import os.path as osp
import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.data import Data, InMemoryDataset, download_url

from data.utils import coomatrix_to_torch_tensor
from data.utils import download_to


class Coraml(InMemoryDataset):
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
        self.url = 'https://github.com/SherylHYX/pytorch_geometric_signed_directed/raw/main/datasets/cora_ml.npz'
        self.root = osp.join(root, 'coraml')
        super(Coraml, self).__init__(self.root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])
        # print(self.data)
        # print(self.slices)

    @property
    def raw_file_names(self):
        return 'cora_ml.npz'

    @property
    def processed_file_names(self):
        return 'cora_ml.pt'
    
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
            # x = torch.tensor(loader['attr_data'], dtype=torch.float)
            # edge_index = torch.tensor((loader['adj_indices'], loader['adj_indptr']), dtype=torch.long)
            # y = torch.tensor(loader.get('labels', []), dtype=torch.long)
            # data = Data(x=x, edge_index=edge_index, y=y)

            adj = sp.csr_matrix((loader['adj_data'], loader['adj_indices'],
                    loader['adj_indptr']), shape=loader['adj_shape'])                
            features = sp.csr_matrix((loader['attr_data'], loader['attr_indices'],
                        loader['attr_indptr']), shape=loader['attr_shape']) 
            y = torch.tensor(loader['labels'], dtype=torch.long)
            row = adj.tocoo().row
            col = adj.tocoo().col
            edge_weight = adj.tocoo().data
            edge_index = np.vstack((row, col))
            features = torch.from_numpy(features.todense()).float()
            adj = torch.from_numpy(adj.todense()).float()
            edge_index = torch.from_numpy(edge_index).long()
            num_nodes = adj.shape[0]
            data = Data(x=features, y=y, edge_index=edge_index, edge_weight=edge_weight, adj=adj, num_nodes=num_nodes, isSplit=False)
        if self.pre_transform is not None:
            data = self.pre_transform(data)
        torch.save(self.collate([data]), self.processed_paths[0])

# if __name__ == "__main__":
#     dataset_path = osp.join(osp.dirname(osp.realpath(__file__)),'..', 'dataset')
#     # dataset = DagDataset(args, 'ogbg_code2', dataset_path)
#     data = Coraml(root = dataset_path )
    # print(data)