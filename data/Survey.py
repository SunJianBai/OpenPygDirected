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


class Survey(InMemoryDataset):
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
        self.root = osp.join(root, 'survey')
        super(Survey, self).__init__(self.root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])
        # print(self.data)
        # print(self.slices)

    @property
    def raw_file_names(self):
        return ['fold_0','fold_1', 'fold_2', 'fold_3', 'fold_4', 'fold_5', 'fold_6', 'fold_7', 'fold_8', 'fold_9']

    @property
    def processed_file_names(self):
        return 'survey.pt'
    
    @property
    def raw_file_paths(self):
        return [osp.join(self.raw_dir, f) for f in self.raw_file_names]

    def download(self):
        return 
        # file_path = self.raw_file_paths[0]
        # if os.path.exists(file_path):
        #     print(f"File {file_path} already exists. Skipping download.")
        #     return
        # print(f"Downloading Coraml dataset from {self.url} to {file_path}")
        # download_to(self.url, file_path) 
        # for name in self.raw_file_names:
        #     download_url('{}/{}'.format(self.url, name), self.raw_dir)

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
        # G = nx.read_edgelist(osp.join(self.raw_file_paths[0], 'train_edges.txt'), 
        #                  delimiter='\t', create_using=nx.DiGraph())
        # adj = nx.adjacency_matrix(G)
        # list_of_nodes = list(G.nodes())
        # node_str2int = dict()
        # for i in range(len(list_of_nodes)):
        #     node = list_of_nodes[i]
        #     node_str2int[node] = i
        # def load_edges(txt_path):
        #     with open(txt_path, 'r') as f:
        #         data = f.readlines()
                
        #     edges = []
        #     for i in range(len(data)):
        #         [src, dst] = data[i].split()
        #         src, dst = node_str2int[src], node_str2int[dst]
        #         edges.append([src, dst])
                
        #     edges = np.array(edges)
        #     return edges
        # val_edges = load_edges(osp.join(self.raw_file_paths[0], 'val_pos_edges.txt'))
        # val_edges_false = load_edges(osp.join(self.raw_file_paths[0], 'val_neg_edges.txt'))
        # test_edges = load_edges(osp.join(self.raw_file_paths[0], 'test_pos_edges.txt'))
        # test_edges_false = load_edges(osp.join(self.raw_file_paths[0], 'test_neg_edges.txt'))
        # train_edges = load_edges(osp.join(self.raw_file_paths[0], 'train_edges.txt'))
        # # get train_edges_false 
        # train_edges_false = []  
        # for nodei in list_of_nodes:
        #     for nodej in list_of_nodes:
        #         if not G.has_edge(nodei, nodej):
        #             src, dst = node_str2int[nodei], node_str2int[nodej]
        #             train_edges_false.append([src, dst])            
        # train_edges_false = np.array(train_edges_false)
        # assert train_edges_false.shape[0] + train_edges.shape[0] == len(G) * len(G) 
        # features = sp.identity(adj.shape[0])
        # train_edges_false = torch.LongTensor(train_edges_false)
        # train_edges = torch.LongTensor(train_edges)
        # val_edges = torch.LongTensor(val_edges)
        # val_edges_false = torch.LongTensor(val_edges_false)
        # test_edges = torch.LongTensor(test_edges)
        # test_edges_false = torch.LongTensor(test_edges_false)
        # k_order_matrices = load_proximity_matrices(osp.join(self.raw_file_paths[0],
        #                                                             'train_graph_kth_order_matrices.pickle'))
        # data = dict()
        # data['node_str2int'] = node_str2int
        # data['node_int2str'] = dict()
        # for node_str in node_str2int:
        #     data['node_int2str'][node_str2int[node_str]] = node_str
        # data['adj_train'] = adj
        # data['features'] = features
        # data['train_edges'], data['train_edges_false'] = train_edges, train_edges_false
        # data['val_edges'], data['val_edges_false'] = val_edges, val_edges_false
        # data['test_edges'], data['test_edges_false'] = test_edges, test_edges_false
        # data.update(k_order_matrices)
        # data['features'] = process_feat(data['features'])
        # data = process_adj(data)
            
        
        # with np.load(self.raw_file_paths[0], allow_pickle=True) as loader:
        #     loader = dict(loader)
        #     # edge_index = torch.tensor((loader['adj_indices'], loader['adj_indptr']), dtype=torch.long)
        #     # y = torch.tensor(loader.get('labels', []), dtype=torch.long)
        #     # data = Data(x=x, edge_index=edge_index, y=y)
        #     x = torch.tensor(loader['node_features'], dtype=torch.float)
        #     y = torch.tensor(loader['node_labels'], dtype=torch.long)
        #     edge_index = torch.tensor(loader['edges'], dtype=torch.long).t()
        #     # row = edge_index[0]
        #     # col = edge_index[1]
        #     adj = to_dense_adj(edge_index)[0]
        #     train_mask = torch.tensor(loader['train_masks'], dtype=torch.bool).t().contiguous()
        #     val_mask = torch.tensor(loader['val_masks'], dtype=torch.bool).t().contiguous()
        #     test_mask = torch.tensor(loader['test_masks'], dtype=torch.bool).t().contiguous() 

        #     # adj = sp.csr_matrix((loader['adj_data'], loader['adj_indices'],
        #     #         loader['adj_indptr']), shape=loader['adj_shape'])                
        #     # features = sp.csr_matrix((loader['attr_data'], loader['attr_indices'],
        #     #             loader['attr_indptr']), shape=loader['attr_shape']) 
        #     # y = torch.tensor(loader['labels'], dtype=torch.long)
        #     # row = adj.tocoo().row
        #     # col = adj.tocoo().col
        #     # edge_weight = adj.tocoo().data
        #     # edge_index = np.vstack((row, col))
        #     # features = torch.from_numpy(features.todense()).float()
        #     # adj = torch.from_numpy(adj.todense()).float()
        #     # edge_index = torch.from_numpy(edge_index).long()
        #     node_num = x.shape[0]
        #     class_num = len(np.unique(y))
        #     data = Data(x=x, y=y, edge_index=edge_index)
        #     data.adj = adj
        #     # data.edge_weight = edge_weight
        #     data.node_num = node_num
        #     data.class_num = class_num
        #     data.train_mask = train_mask
        #     data.val_mask = val_mask
        #     data.test_mask = test_mask
        # if self.pre_transform is not None:
        #     data = self.pre_transform(data)
        # torch.save(self.collate([data]), self.processed_paths[0])






        # x = torch.tensor(data['features'], dtype=torch.float)
        # y = torch.tensor(data['labels'], dtype=torch.long)

        # edges = [[(i, j) for j in js] for i, js in enumerate(data['links'])]
        # edges = list(chain(*edges))
        # edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

        # train_mask = torch.tensor(data['train_masks'], dtype=torch.bool)
        # train_mask = train_mask.t().contiguous()

        # val_mask = torch.tensor(data['val_masks'], dtype=torch.bool)
        # val_mask = val_mask.t().contiguous()

        # test_mask = torch.tensor(data['test_mask'], dtype=torch.bool)

        # stopping_mask = torch.tensor(data['stopping_masks'], dtype=torch.bool)
        # stopping_mask = stopping_mask.t().contiguous()

        # data = Data(x=x, y=y, edge_index=edge_index, train_mask=train_mask,
        #             val_mask=val_mask, test_mask=test_mask,
        #             stopping_mask=stopping_mask)

        # if self.pre_transform is not None:
        #     data = self.pre_transform(data)

        # torch.save(self.collate([data]), self.processed_paths[0])
if __name__ == "__main__":
    dataset_path = osp.join(osp.dirname(osp.realpath(__file__)),'..', 'dataset')
    # dataset = DagDataset(args, 'ogbg_code2', dataset_path)
    data = Survey(root = dataset_path )
    print(data)