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
from data.utils import dhypr_init
from data.utils import load_proximity_matrices, process_adj, process_feat
from data.utils import download_to


class Air(InMemoryDataset):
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
        self.root = osp.join(root, 'air')
        super(Air, self).__init__(self.root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])
        # print(self.data)
        # print(self.slices)

    @property
    def raw_file_names(self):
        return ['fold_0','fold_1', 'fold_2', 'fold_3', 'fold_4', 'fold_5', 'fold_6', 'fold_7', 'fold_8', 'fold_9']

    @property
    def processed_file_names(self):
        return 'air.pt'
    
    @property
    def raw_file_paths(self):
        return [osp.join(self.raw_dir, f) for f in self.raw_file_names]

    def download(self):
        return 


    def process(self):
        loader = dhypr_init(self.raw_file_paths[0])#得到的是一个字典
        loader.keys()
        x = loader['features']
        edge_idex = torch.cat([loader['train_edges'],loader['val_edges'],loader['test_edges']], dim =0)
        data = Data(x = x, edge_index= edge_idex)
        data.adj_train = loader['adj_train']
        data.train_edges = loader['train_edges']
        data.train_edges_false = loader['train_edges_false']
        data.val_edges = loader['val_edges']
        data.val_edges_false = loader['val_edges_false']
        data.test_edges = loader['test_edges']
        data.test_edges_false = loader['test_edges_false']
        data.a1_d_i = loader['a1_d_i']
        data.a1_d_o = loader['a1_d_o']
        data.a1_n_i = loader['a1_n_i']
        data.a1_n_o = loader['a1_n_o']
        data.a2_d_i = loader['a2_d_i']
        data.a2_d_o = loader['a2_d_o']
        data.a2_n_i = loader['a2_n_i']
        data.a2_n_o = loader['a2_n_o']
        data.a3_d_i = loader['a3_d_i']
        data.a3_d_o = loader['a3_d_o']
        data.a3_n_i = loader['a3_n_i']
        data.a3_n_o = loader['a3_n_o']
        data.adj_train_norm = loader['adj_train_norm']
        if self.pre_transform is not None:
            data = self.pre_transform(data)
        torch.save(self.collate([data]), self.processed_paths[0])

if __name__ == "__main__":
    dataset_path = osp.join(osp.dirname(osp.realpath(__file__)),'..', 'dataset')
    # dataset = DagDataset(args, 'ogbg_code2', dataset_path)
    data = Air(root = dataset_path )
    print(data)