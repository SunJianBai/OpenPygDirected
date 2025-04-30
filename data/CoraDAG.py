from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from typing import Optional, Callable
import scipy
import scipy.io
from sklearn.preprocessing import label_binarize
import torch_geometric.transforms as T
import os.path as osp
# from data_utils import rand_train_test_idx, even_quantile_labels, to_sparse_tensor, dataset_drive_url, class_rand_splits
from torch_geometric.datasets import Planetoid, Amazon, Coauthor
from torch_geometric.utils import degree
import os
from torch_geometric.data import Data, InMemoryDataset

import networkx as nx
import scipy.sparse as sp

from ogb.nodeproppred import NodePropPredDataset
from torch_geometric.data import Data
from torch_geometric.utils.convert import to_networkx, from_networkx

from data.utils import index_to_mask

class CoraDAG(InMemoryDataset):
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
        self.root = osp.join(root, 'cora')
        super(CoraDAG, self).__init__(self.root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])
        # print(self.data)
        # print(self.slices)

    @property
    def raw_file_names(self):
        return ['cora.cites', 'cora.content']

    @property
    def processed_file_names(self):
        return 'coradag.pt'
    
    @property
    def raw_file_paths(self):
        return [osp.join(self.raw_dir, f) for f in self.raw_file_names]

    def download(self):
        return
        file_path = self.raw_file_paths[0]
        if os.path.exists(file_path):
            print(f"File {file_path} already exists. Skipping download.")
            return
        print(f"Downloading Coraml dataset from {self.url} to {file_path}")
        download_to(self.url, file_path) 
        # for name in self.raw_file_names:
        #     download_url('{}/{}'.format(self.url, name), self.raw_dir)

    def process(self):
        edgelist = pd.read_csv(self.raw_file_paths[0], sep='\t', header=None, names=["target", "source"])
        edgelist["label"] = "cites"
        Gnx = nx.from_pandas_edgelist(edgelist, edge_attr="label", source='source', target='target', create_using=nx.DiGraph)
        nx.set_node_attributes(Gnx, "paper", "label")
        feature_names = ["w_{}".format(ii) for ii in range(1433)]
        column_names =  feature_names + ["subject"]
        node_data = pd.read_csv(self.raw_file_paths[1], sep='\t', header=None, names=column_names)
        node_data['subject'] =  node_data['subject'].replace({'Case_Based': 0,'Genetic_Algorithms':1,'Neural_Networks':2,'Probabilistic_Methods':3,'Reinforcement_Learning':4,'Rule_Learning':5,'Theory':6})
        new_nodes = {old_node: new_node for new_node, old_node in enumerate(node_data.index)}
        new_G = nx.DiGraph()
        for i in range(Gnx.number_of_nodes()):
            new_G.add_node(i)
        for old_edge in Gnx.edges:
            new_start = new_nodes[old_edge[0]]
            new_end = new_nodes[old_edge[1]]
            new_G.add_edge(new_start, new_end)
        print(new_G)
        new_G_undirected = new_G.to_undirected()
        edge_index_undirected = from_networkx(new_G_undirected).edge_index
        cycles = nx.simple_cycles(new_G)
        # print(len(list(cycles)))
        count=0 
        while True:
            try:
                count+=1
                cycle = nx.find_cycle(new_G, orientation='original')
                # print(*cycle[0][:2])
                new_G.remove_edge(*cycle[0][:2])
            except nx.exception.NetworkXNoCycle:
                break
        # print(node_data.iloc[14])
        tx = torch.from_numpy(node_data.values[:,:1433])
        y = torch.from_numpy(node_data.values[:,-1])
        TC = nx.transitive_closure_dag(new_G)
        print(TC)
        edge_index = from_networkx(TC).edge_index
        print(edge_index)
        data = Data(x=tx, edge_index=edge_index, y=y)
        data.edge_index_undirected = edge_index_undirected
        print(data)
        indices = []
        num_classes = 7
        for i in range(num_classes):
            index = torch.nonzero(data.y == i).view(-1)
            index = index[torch.randperm(index.size(0))]
            indices.append(index)

        train_index = torch.cat([i[:20] for i in indices], dim=0)

        rest_index = torch.cat([i[20:] for i in indices], dim=0)
        rest_index = rest_index[torch.randperm(rest_index.size(0))]

        data.train_mask = index_to_mask(train_index, size=data.num_nodes)
        data.val_mask = index_to_mask(rest_index[:500], size=data.num_nodes)
        data.test_mask = index_to_mask(rest_index[500:1500], size=data.num_nodes)
        print(data)
        for index in range(data.x.shape[0]):
            value = data.x[index,:]
            value = value - value.min()
            value = value / value.max()
            data.x[index,:] = value
        # edge_index = data.edge_index_undirected
        # node_feat = data.x.float()
        # label = data.y
        # num_nodes = data.num_nodes

        # dataset = NCDataset(name)

        # dataset.train_idx = torch.where(data.train_mask)[0]
        # dataset.valid_idx = torch.where(data.val_mask)[0]
        # dataset.test_idx = torch.where(data.test_mask)[0]

        # dataset.graph = {'edge_index_dag': data.edge_index,
        #                 'edge_index': data.edge_index_undirected,
        #                 'node_feat': node_feat,
        #                 'edge_feat': None,
        #                 'num_nodes': num_nodes}
        # dataset.label = label
        
        # data = Data(x=x, y=y, edge_index=edge_index, adj=adj, num_nodes=num_nodes, train_masks=train_masks, val_masks=val_masks, test_masks=test_masks)
        if self.pre_transform is not None:
            data = self.pre_transform(data)
        torch.save(self.collate([data]), self.processed_paths[0])



if __name__ == "__main__":
    dataset_path = osp.join(osp.dirname(osp.realpath(__file__)),'..', 'dataset')
    # dataset = DagDataset(args, 'ogbg_code2', dataset_path)
    data = CoraDAG(root = dataset_path )
    print(data)



# def load_dataset(data_dir, dataname, sub_dataname='', dag=0):
#     if dataname in ('cora', 'citeseer', 'pubmed'):
#         dataset = load_planetoid_dataset(data_dir, dataname, dag=dag)
#     else:
#         raise ValueError('Invalid dataname')
#     return dataset




# def index_to_mask(index, size):
#     mask = torch.zeros(size, dtype = torch.bool, device = index.device)
#     mask[index] = 1

#     return mask

# def load_planetoid_dataset(data_dir, name, dag):
#     if dag==0:
#         transform = T.NormalizeFeatures()
#         torch_dataset = Planetoid(root=f'{data_dir}Planetoid',
#                                 name=name, transform=transform)
#         # torch_dataset = Planetoid(root=f'{DATAPATH}Planetoid', name=name)
#         data = torch_dataset[0]

#         node_feat = data.x
#         label = data.y
#         num_nodes = data.num_nodes

#         dataset = NCDataset(name)

#         dataset.train_idx = torch.where(data.train_mask)[0]
#         dataset.valid_idx = torch.where(data.val_mask)[0]
#         dataset.test_idx = torch.where(data.test_mask)[0]

#         dataset.graph = {
#                         'edge_index': data.edge_index,
#                         'node_feat': node_feat,
#                         'edge_feat': None,
#                         'num_nodes': num_nodes}
#         dataset.label = label
#     else:
#         if(name=='cora'):
#             data_dir = os.path.expanduser("./cora")
#             print("Data directory:", data_dir)
#             file_path = os.path.join(data_dir, "cora.cites")
#             print("File path:", file_path)
#             edgelist = pd.read_csv(os.path.join(data_dir, "cora.cites"), sep='\t', header=None, names=["target", "source"])
#             edgelist["label"] = "cites"
#             Gnx = nx.from_pandas_edgelist(edgelist, edge_attr="label", source='source', target='target', create_using=nx.DiGraph)
#             nx.set_node_attributes(Gnx, "paper", "label")
#             feature_names = ["w_{}".format(ii) for ii in range(1433)]
#             column_names =  feature_names + ["subject"]
#             node_data = pd.read_csv(os.path.join(data_dir, "cora.content"), sep='\t', header=None, names=column_names)
#             node_data['subject'] =  node_data['subject'].replace({'Case_Based': 0,'Genetic_Algorithms':1,'Neural_Networks':2,'Probabilistic_Methods':3,'Reinforcement_Learning':4,'Rule_Learning':5,'Theory':6})
#             new_nodes = {old_node: new_node for new_node, old_node in enumerate(node_data.index)}
#             new_G = nx.DiGraph()
#             for i in range(Gnx.number_of_nodes()):
#                 new_G.add_node(i)

#             for old_edge in Gnx.edges:
#                 new_start = new_nodes[old_edge[0]]
#                 new_end = new_nodes[old_edge[1]]
#                 new_G.add_edge(new_start, new_end)
#             print(new_G)
#             new_G_undirected = new_G.to_undirected()
#             edge_index_undirected = from_networkx(new_G_undirected).edge_index
#             cycles = nx.simple_cycles(new_G)
#             # print(len(list(cycles)))
#             count=0 
#             while True:
#                 try:
#                     count+=1
#                     cycle = nx.find_cycle(new_G, orientation='original')
#                     # print(*cycle[0][:2])
#                     new_G.remove_edge(*cycle[0][:2])
#                 except nx.exception.NetworkXNoCycle:
#                     break
#             # print(node_data.iloc[14])
#             tx = torch.from_numpy(node_data.values[:,:1433])
#             y = torch.from_numpy(node_data.values[:,-1])
#             TC = nx.transitive_closure_dag(new_G)
#             print(TC)
#             edge_index = from_networkx(TC).edge_index
#             print(edge_index)
#             data = Data(x=tx, edge_index=edge_index, y=y)
#             data.edge_index_undirected = edge_index_undirected
#             print(data)
#             indices = []
#             num_classes = 7
#             for i in range(num_classes):
#                 index = torch.nonzero(data.y == i).view(-1)
#                 index = index[torch.randperm(index.size(0))]
#                 indices.append(index)

#             train_index = torch.cat([i[:20] for i in indices], dim=0)

#             rest_index = torch.cat([i[20:] for i in indices], dim=0)
#             rest_index = rest_index[torch.randperm(rest_index.size(0))]

#             data.train_mask = index_to_mask(train_index, size=data.num_nodes)
#             data.val_mask = index_to_mask(rest_index[:500], size=data.num_nodes)
#             data.test_mask = index_to_mask(rest_index[500:1500], size=data.num_nodes)
#             for index in range(data.x.shape[0]):
#                 value = data.x[index,:]
#                 value = value - value.min()
#                 value = value / value.max()
#                 data.x[index,:] = value
#             edge_index = data.edge_index_undirected
#             node_feat = data.x.float()
#             label = data.y
#             num_nodes = data.num_nodes

#             dataset = NCDataset(name)

#             dataset.train_idx = torch.where(data.train_mask)[0]
#             dataset.valid_idx = torch.where(data.val_mask)[0]
#             dataset.test_idx = torch.where(data.test_mask)[0]

#             dataset.graph = {'edge_index_dag': data.edge_index,
#                             'edge_index': data.edge_index_undirected,
#                             'node_feat': node_feat,
#                             'edge_feat': None,
#                             'num_nodes': num_nodes}
#             dataset.label = label
#         elif(name=='citeseer'):
#             data_dir = os.path.expanduser("./citeseer")
#             edgelist = pd.read_csv(os.path.join(data_dir, "citeseer.cites"), sep='\t', header=None, names=["target", "source"])
#             edgelist["label"] = "cites"
#             Gnx = nx.from_pandas_edgelist(edgelist, edge_attr="label", source='source', target='target', create_using=nx.DiGraph)
#             nx.set_node_attributes(Gnx, "paper", "label")
#             feature_names = ["w_{}".format(ii) for ii in range(3703)]
#             column_names =  feature_names + ["subject"]
#             node_data = pd.read_csv(os.path.join(data_dir, "citeseer.content"), sep='\t', header=None, names=column_names)
#             node_data['subject'] =  node_data['subject'].replace({'Agents': 0,'IR':1,'DB':2,'ML':3,'HCI':4,'AI':5})
#             new_nodes = {str(old_node): new_node for new_node, old_node in enumerate(node_data.index)}
#             # print(Gnx.number_of_edges())
#             new_G = nx.DiGraph()
#             for i in range(Gnx.number_of_nodes()):
#                 new_G.add_node(i)
#             # print(new_nodes)
#             for old_edge in Gnx.edges:
#                 try:
#                     new_start = new_nodes[str(old_edge[0])]
#                     new_end = new_nodes[str(old_edge[1])]
#                     new_G.add_edge(new_start, new_end)
#                 except:
#                     continue
#             # print(new_G.number_of_edges())
#             new_G_undirected = new_G.to_undirected()
#             edge_index_undirected = from_networkx(new_G_undirected).edge_index
#             cycles = nx.simple_cycles(new_G)
#             # print(len(list(cycles)))
#             count=0 
#             while True:
#                 try:
#                     count+=1
#                     cycle = nx.find_cycle(new_G, orientation='original')
#                     # print(*cycle[0][:2])
#                     new_G.remove_edge(*cycle[0][:2])
#                 except nx.exception.NetworkXNoCycle:
#                     break
#             print(new_G.number_of_edges())
#             # print(node_data.iloc[14])
#             tx = torch.from_numpy(node_data.values[:,:3703])
#             y = torch.from_numpy(node_data.values[:,-1])
#             TC = nx.transitive_closure_dag(new_G)
#             print(TC)
#             edge_index = from_networkx(TC).edge_index
#             # print(edge_index)
#             data = Data(x=tx, edge_index=edge_index, y=y)
#             data.edge_index_undirected = edge_index_undirected
#             # print(data)
#             indices = []
#             num_classes = 6
#             for i in range(num_classes):
#                 index = torch.nonzero(data.y == i).view(-1)
#                 index = index[torch.randperm(index.size(0))]
#                 indices.append(index)

#             train_index = torch.cat([i[:20] for i in indices], dim=0)

#             rest_index = torch.cat([i[20:] for i in indices], dim=0)
#             rest_index = rest_index[torch.randperm(rest_index.size(0))]

#             data.train_mask = index_to_mask(train_index, size=data.num_nodes)
#             data.val_mask = index_to_mask(rest_index[:500], size=data.num_nodes)
#             data.test_mask = index_to_mask(rest_index[500:1500], size=data.num_nodes)
#             for index in range(data.x.shape[0]):
#                 value = data.x[index,:]
#                 value = value - value.min()
#                 value = value / value.max()
#                 data.x[index,:] = value
#             edge_index = data.edge_index_undirected
#             node_feat = data.x.float()
#             label = data.y
#             num_nodes = data.num_nodes

#             dataset = NCDataset(name)

#             dataset.train_idx = torch.where(data.train_mask)[0]
#             dataset.valid_idx = torch.where(data.val_mask)[0]
#             dataset.test_idx = torch.where(data.test_mask)[0]

#             dataset.graph = {'edge_index_dag': data.edge_index,
#                             'edge_index': data.edge_index_undirected,
#                             'node_feat': node_feat,
#                             'edge_feat': None,
#                             'num_nodes': num_nodes}
#             # print(data.edge_index_undirected.shape,data.edge_index.shape)
#             dataset.label = label

#     return dataset


