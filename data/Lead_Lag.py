import networkx as nx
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
from data.utils import set_hermitian_features


class Lead_Lag(InMemoryDataset):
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
        self.root = osp.join(root, 'lead_lag')
        super(Lead_Lag, self).__init__(self.root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])
        # print(self.data)
        # print(self.slices)

    @property
    def raw_file_names(self):
        return ['2001','2002', '2003', '2004', '2005', '2006', '2007', '2008', '2009', '2010',
                '2011','2012', '2013', '2014', '2015', '2016', '2017', '2018', '2019']

    @property
    def processed_file_names(self):
        return 'lead_lag.pt'
    
    @property
    def raw_file_paths(self):
        return [osp.join(self.raw_dir, f) for f in self.raw_file_names]

    def download(self):
        return 

    def process(self):
        adj = sp.load_npz(osp.join(self.raw_file_paths[0], 'adj.npz'))
        y = np.load(osp.join(self.raw_file_paths[0], 'labels.npy'))
        y= torch.tensor(y, dtype=torch.long)
        num_clusters = 10
        x = set_hermitian_features(adj, num_clusters)
        edge_index = torch.LongTensor(adj.nonzero())
        data = Data(x=x, edge_index= edge_index, y=y, A=sp.csr_matrix(adj))
        


        if self.pre_transform is not None:
            data = self.pre_transform(data)
        torch.save(self.collate([data]), self.processed_paths[0])

if __name__ == "__main__":
    dataset_path = osp.join(osp.dirname(osp.realpath(__file__)),'..', 'dataset')
    # dataset = DagDataset(args, 'ogbg_code2', dataset_path)
    data = Lead_Lag(root = dataset_path )
    print(data)