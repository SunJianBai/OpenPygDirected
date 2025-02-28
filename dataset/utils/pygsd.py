import json
import os.path
import os.path as osp
import pickle as pkl
from itertools import chain

from torch_geometric.datasets import Planetoid, Twitch, IMDB, Flickr, Reddit
import torch_geometric.transforms as T

import numpy as np
import scipy.sparse as sp
import torch
from torch_sparse import coalesce

from dataset.utils.base_data import Graph
from dataset.utils.base_dataset import NodeDataset
from dataset.utils.link_split import link_class_split
from dataset.utils.node_split import node_class_split
from dataset.utils.utils import pkl_read_file, download_to, remove_self_loops, coomatrix_to_torch_tensor, edge_homophily, \
    node_homophily, linkx_homophily, set_spectral_adjacency_reg_features

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class GCN_gen(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers):
        super(GCN_gen, self).__init__()

        self.convs = nn.ModuleList()
        self.convs.append(
            GCNConv(in_channels, hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(
                GCNConv(hidden_channels, hidden_channels))
        self.convs.append(
            GCNConv(hidden_channels, out_channels))

        self.activation = F.relu

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()

    def forward(self, x, edge_index, edge_weight=None):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index, edge_weight)
            x = self.activation(x)
        x = self.convs[-1](x, edge_index)
        return x

class PyGSDDataset(NodeDataset):
    """
    Dataset description: arXiv'22 PyTorch Geometric Signed Directed: A Software Package on Graph Neural Networks for Signed and Directed Graphs, PyGSD https://arxiv.org/pdf/2202.10793.pdf.
    Notably, in the version of the directed networks, we select the original Chameleon, Squirrel datasets from ICLR'20 GEOM-GCN: GEOMETRIC GRAPH CONVOLUTIONAL NETWORKS, https://arxiv.org/pdf/2002.05287.pdf and NeurIPS'22 Revisiting Heterophily For Graph Neural Networks, https://arxiv.org/pdf/2210.07606.pdf.

    -> CoraML:      unsigned & directed & unweighted network.
    -> CiteSeer:    unsigned & directed & unweighted network. (Directed version of Planetoid (CiteSeer))
    -> Chameleon:   unsigned & directed & unweighted network. (Directed version of Chameleon)
    -> Squirrel:    unsigned & directed & unweighted network. (Directed version of Squirrel)
    -> WikiCS:      unsigned & directed & unweighted network.
    -> Slashdot:    unsigned & directed & unweighted network. (Unsigned version of Slashdot)
    -> Epinions:    unsigned & directed & unweighted network. (Unsigned version of Epinions)
    -> WikiTalk:    unsigned & directed & unweighted network.

    We remove the additional multiple and self-loop edges and normalize the graph to a directed network, hence the differences with the original report -> arXiv'22 PyTorch Geometric Signed Directed: A Software Package on Graph Neural Networks for Signed and Directed Graphs, PyGSD https://arxiv.org/pdf/2202.10793.pdf and NeurIPS'22 Revisiting Heterophily For Graph Neural Networks, https://arxiv.org/pdf/2210.07606.pdf.
    Edge
    -> CiteSeer:    4715 -> 4591
    -> Chameleon:   36,101 -> 36,051
    -> Squirrel:    217,073 -> 216,933
    -> WikiCS:      297,110 -> 290,519

    We remove the additional multiple and self-loop edges and normalize the graph to a directed network, hence the differences with the original report -> arXiv'22 PyTorch Geometric Signed Directed: A Software Package on Graph Neural Networks for Signed and Directed Graphs, PyGSD https://arxiv.org/pdf/2202.10793.pdf an AAAI'21 SDGNN: Learning Node Representation for Signed Directed Networks, https://arxiv.org/pdf/2101.02390.pdf.
    Node
    -> Slashdot:    82,140 -> 75,144
    -> Epinions:    131,580 -> 114,467

    CoraML:     popular citation networks with node labels corresponding to scientific subareas.
                2,995 nodes, 8,416 edges, 2879 feature dimensions, 7 classes num.
                Edge homophily: 0.7921, Node homophily:0.8079, Linkx homophily:0.7438.

    CiteSeer:   popular citation networks with node labels corresponding to scientific subareas.
                3,312 nodes, 4,591 edges, 3703 feature dimensions, 6 classes num.
                Edge homophily: 0.7393, Node homophily:0.7251, Linkx homophily:0.6268.

    Chameleon:  Nodes represent articles from the English Wikipedia, and edges reflect mutual links between them.
                Node features indicate the presence of particular nouns in the articles.
                Nodes are grouped into five categories based on the average monthly traffic of the web page.
                2,277 nodes, 36,051 edges, 2325 feature dimensions, 5 classes num.
                Edge homophily: 0.2339, Node homophily:0.247, Linkx homophily:0.062.

    Squirrel:   Nodes represent articles from the English Wikipedia, and edges reflect mutual links between them.
                Node features indicate the presence of particular nouns in the articles.
                Nodes are grouped into five categories based on the average monthly traffic of the web page.
                5,201 nodes, 216,933 edges, 2089 feature dimensions, 5 classes num.
                Edge homophily: 0.2234, Node homophily:0.2156, Linkx homophily:0.0254.

    WikiCS:     Collection of Computer Science articles.
                11,701 nodes, 290,519 edges, 300 feature dimensions, 10 classes num.
                Edge homophily: 0.6885, Node homophily:0.6743, Linkx homophily:0.597.

    Slashdot:   Slashdot is from a technology-related news website with user communities.
                The website introduced Slashdot Zoo features that allow users to tag each other as friends or foes.
                The dataset is a common signed social network with friends and enemies labels.
                In our experiments, we consider only friendships.
                75,144 nodes, 425,072 edges, 100 feature dimensions, No labels

    Epinions:   It is a who-trust-whom online social network of a consumer review site Epinions.com.
                Members of the site can indicate their trust or distrust of the reviews of others.
                The network reflects people's opinions on others.
                In our experiments, we consider only trust relationship.
                114,467 nodes, 717,129 edges, 100 feature dimensions, No labels

    WikiTalk:   It contains all users and discussion from the inception of Wikipedia until Jan. 2008.
                Nodes in the network represent Wikipedia users
                Directed edge from node vi to node vj denotes that user i edited at least once a talk page of user j.
                2,388,953 nodes, 5,018,445 edges, 100 feature dimensions, No labels


    Node split:
        ogbn-arxiv:
            official:   We propose to train on papers published until 2017,
                        validate on those published in 2018,
                        and test on those published since 2019.
                        train/val/test = 90,941/29,799/48,603
        CoraML & CiteSeer
            official:
                train_idx: classes num * 20
                val_idx: 500
                test_idx: all remain nodes: 2995 - (7 * 20) - 500 = 2355
                seed_idx: 0
        Chameleon & Squirrel
            official:
                train_idx/val/test = 60%/20%/20%
                (10 random data split results)
        WikiCS
        We split the nodes in each class into two sets, 50% for the test set and 50% potentially visible.
        From the visible set, we generated 20 different splits of training, validation and early-stopping sets:
        5% of the nodes in each class were used for training in each split,
        22.5% were used to evaluate the early-stopping criterion, and
        22.5% were used as the validation set for hyperparameter tuning.
            official:
                train/val/test/stopping = 580/1769/5847/3505
                (20 random data split results)

    Edge split:
        CoraML & CiteSeer & Chameleon & Squirrel & WikiCS & Slashdot & Epinions & arxiv & WikiTalk
            official:
                train_idx/val/test = 80%/15%/5%
                (10 random data split results)
    """
    """    
def load_data(dataset, scope_flag, path="../dataset/"):
    print('Loading {} dataset...'.format(dataset))
    adj = sp.load_npz(path+dataset+"/adj.npz")#数据格式<class 'scipy.sparse._coo.coo_matrix'>
    print(adj.A[0,0])
    features = sp.load_npz(path+dataset+"/feat.npz")#数据格式<class 'scipy.sparse._coo.coo_matrix'>
    labels = np.load(path+dataset+"/label.npy")#array类型
    labels = encode_onehot(labels)#onehot向量
    idx_train5 = np.load(path+dataset+"/train5.npy")
    idx_train10 = np.load(path+dataset+"/train10.npy")
    idx_train20 = np.load(path+dataset+"/train20.npy")
    idx_train = [idx_train5, idx_train10, idx_train20]
    idx_val = np.load(path+dataset+"/val.npy")
    idx_test = np.load(path+dataset+"/test.npy")
    
    laplace = sp.eye(adj.shape[0]) - normalize_adj(adj)
    if scope_flag == 1:
        scope = torch.load(path+dataset+"/scope_1.pt")
    if scope_flag == 2:
        scope = torch.load(path+dataset+"/scope_2.pt")
    return adj, features, labels, idx_train, idx_val, idx_test, laplace, scope

    """

    def __init__(self, args, name, root, k, node_split, node_split_id=0, edge_split="direction", edge_split_id=0):
        super(PyGSDDataset, self).__init__(root, name, k)
        self.read_file()
        self.node_split = node_split
        self.node_split_id = node_split_id
        self.edge_split = edge_split
        self.edge_split_id = edge_split_id
        self.cache_node_split = osp.join(self.raw_dir, "{}-node-splits".format(self.name))
        self.cache_edge_split = osp.join(self.raw_dir, "{}-edge-splits".format(self.name))
 
        if self.name in ['wikics', 'roman-empire', 'amazon-rating', 'tolokers', "squirrelfilterdir", "chameleonfilterdir", 
                         "actor", "texas", "cornell", "wisconsin"]:
            self.official_split = self.raw_file_paths[0]
        else:
            self.official_split = None

        if self.name not in ("wikitalk", "slashdot", "epinions"):
            if name in ("cora", "citeseer", "pubmed", "twitch"):
                file_name = "./data/"+self.name+"/raw/"+self.name+"-node-splits.npy"
                if os.path.exists(file_name):
                    self.train_idx, self.val_idx, self.test_idx, self.seed_idx, self.stopping_idx = \
                        node_class_split(name=name.lower(), data=self.data, cache_node_split=self.cache_node_split,
                                         official_split=self.official_split, split=self.node_split,
                                         node_split_id=self.node_split_id, train_size_per_class=20, val_size=500)
            else:
                self.train_idx, self.val_idx, self.test_idx, self.seed_idx, self.stopping_idx = \
                node_class_split(name=name.lower(), data=self.data, cache_node_split=self.cache_node_split,
                                 official_split=self.official_split, split=self.node_split,
                                 node_split_id=self.node_split_id, train_size_per_class=20, val_size=500)

        edge_index = torch.from_numpy(np.vstack((self.edge.row.numpy(), self.edge.col.numpy()))).long()
        self.edge_index = edge_index
        if self.name not in ("cora", "citeseer", "pubmed", "twitch", "IMDB", "flickr", "reddit"):
            self.observed_edge_idx, self.observed_edge_weight, self.train_edge_pairs_idx, self.val_edge_pairs_idx, \
            self.test_edge_pairs_idx, self.train_edge_pairs_label, self.val_edge_pairs_label, self.test_edge_pairs_label = \
                link_class_split(edge_index=edge_index, A=self.edge.sparse_matrix,
                             cache_edge_split=self.cache_edge_split, task=self.edge_split,
                             edge_split_id=self.edge_split_id, prob_val=0.15, prob_test=0.05, )
        self.num_node_classes = self.num_classes
        if edge_split in ("existence", "direction", "sign"):
            self.num_edge_classes = 2
        elif edge_split in ("three_class_digraph"):
            self.num_edge_classes = 3
        elif edge_split in ("four_class_signed_digraph"):
            self.num_edge_classes = 4
        elif edge_split in ("five_class_signed_digraph"):
            self.num_edge_classes = 5
        else:
            self.num_edge_classes = None
        if args.heterophily and self.name not in ("wikitalk", "slashdot", "epinions"):
            self.edge_homophily = edge_homophily(self.adj, self.y)
            self.node_homophily = node_homophily(self.adj, self.y)
            self.linkx_homophily = linkx_homophily(self.adj, self.y)

    @property
    def raw_file_paths(self):
        dataset_name = {
            'coraml': 'cora_ml.npz',
            'citeseerdir': 'citeseer.npz',
            'tolokers': 'tolokers.npz',
            'amazon-computers': 'amazon_electronics_computers.npz',
            'slashdot': 'slashdot.csv',
            'epinions': 'epinions.csv',
            'texas': 'texas.npz',
            'cornell': 'cornell.npz',
            'wisconsin': 'wisconsin.npz',
            'squirrelfilterdir':'squirrel_filtered_directed.npz',
            'chameleonfilterdir':'chameleon_filtered_directed.npz',
            'actor': 'actor.npz',
            'roman-empire':'roman_empire.npz',
            'amazon-rating':'amazon_ratings.npz',
            'wikitalk': 'wikitalk.npz',
        }
        if self.name in ("coraml", "citeseerdir", "wikitalk", "slashdot", "epinions", "amazon-computers", "tolokers", 
                         "roman-empire", "amazon-rating", "squirrelfilterdir", "chameleonfilterdir", "actor", "texas", "cornell", "wisconsin"):
            filename = dataset_name[self.name]
            return [osp.join(self.raw_dir, filename)]

        elif self.name == "wikics":
            filenames = ["data.json", "metadata.json", "statistics.json"]
            return [osp.join(self.raw_dir, filename) for filename in filenames]

        elif self.name in ("cora", "citeseer", "pubmed", "twitch", "IMDB", "flickr", "reddit"):
            return self.raw_dir

    @property
    def processed_file_paths(self):
        return osp.join(self.processed_dir, f"{self.name}.graph")

    def read_file(self):
        self.data = pkl_read_file(self.processed_file_paths)
        self.edge = self.data.edge
        self.node = self.data.node
        self.x = self.data.x
        self.y = self.data.y
        self.adj = self.data.adj
        self.num_features = self.data.num_features
        self.num_classes = self.data.num_classes
        self.num_node = self.data.num_node
        self.num_edge = self.data.num_edge

    def download(self):
        dataset_drive_url = {
            'coraml': 'https://github.com/SherylHYX/pytorch_geometric_signed_directed/raw/main/datasets/cora_ml.npz',
            'citeseerdir': 'https://github.com/SherylHYX/pytorch_geometric_signed_directed/raw/main/datasets/citeseer.npz',
            'wikitalk': 'https://github.com/SherylHYX/pytorch_geometric_signed_directed/tree/main/datasets/wikitalk.npz',
            'wikics': 'https://github.com/pmernyei/wiki-cs-dataset/raw/master/dataset',
            'slashdot': 'https://github.com/SherylHYX/pytorch_geometric_signed_directed/tree/main/datasets/slashdot.csv',
            'epinions': 'https://github.com/SherylHYX/pytorch_geometric_signed_directed/tree/main/datasets/epinions.csv',
        }
        file_url = dataset_drive_url[self.name]
        if self.name in ("coraml", "citeseerdir", "wikitalk", "slashdot", "epinions"):
            print("Download:{} to {}".format(file_url, self.raw_file_paths[0]))
            download_to(file_url, self.raw_file_paths[0])

        elif self.name == "wikics":
            print(file_url + "/data.json", self.raw_file_paths[0])
            print("Download:{} to {}".format(file_url + "/metadata.json", self.raw_file_paths[1]))
            download_to(file_url + "/metadata.json", self.raw_file_paths[1])
            print("Download:{} to {}".format(file_url + "/statistics.json", self.raw_file_paths[2]))
            download_to(file_url + "/statistics.json", self.raw_file_paths[2])

    def process(self):
        print("processing...")
        if self.name in ("coraml", "citeseerdir"):
            with np.load(self.raw_file_paths[0], allow_pickle=True) as loader:
                loader = dict(loader)
                edge_index = sp.csr_matrix((loader['adj_data'], loader['adj_indices'],
                                            loader['adj_indptr']), shape=loader['adj_shape'])
                features = sp.csr_matrix((loader['attr_data'], loader['attr_indices'],
                                          loader['attr_indptr']), shape=loader['attr_shape'])
                labels = loader.get('labels')

            edge_index = edge_index.tocoo()
            edge_index = coomatrix_to_torch_tensor(edge_index)
            undi_edge_index = torch.unique(edge_index, dim=1)
            undi_edge_index = remove_self_loops(undi_edge_index)[0]
            row, col = undi_edge_index
            edge_weight = torch.ones(len(row))

            features = torch.from_numpy(features.todense()).float()
            num_node = features.shape[0]
            labels = torch.from_numpy(labels).long()

        elif self.name in ("cora", "citeseer", "pubmed"):
            transform = T.NormalizeFeatures()
            data_dir = "./data/"+self.name+"/raw/"
            pre_dataset = Planetoid(root=data_dir,
                                    name=self.name, transform=transform)
            dataset = pre_dataset[0]

            edge_index = dataset.edge_index
            x = dataset.x
            spu_feat_num = int(x.size(1) / 4)
            env_num=1
            class_num = dataset.y.max().item()+1
            node_idx_list = [torch.arange(dataset.num_nodes) + i*dataset.num_nodes for i in range(env_num)]
            print("creating new synthetic data...")
            x_list, edge_index_list, y_list, env_list = [], [], [], []
            idx_shift = 0
            Generator_x = GCN_gen(in_channels=class_num, hidden_channels=10, out_channels=spu_feat_num, num_layers=2)
            Generator_noise = nn.Linear(env_num, spu_feat_num)
            with torch.no_grad():
                for i in range(env_num):
                    label_new = F.one_hot(dataset.y, class_num).squeeze(1).float()
                    context_ = torch.normal(mean=i, std=1, size=(x.size(0), env_num))
                    context_[:, i] = 1
                    x2 = Generator_x(label_new, edge_index) + Generator_noise(context_)
                    x2 += torch.ones_like(x2).normal_(0, 1)
                    x_new = torch.cat([x, x2], dim=1)
                    x_list.append(x_new)
                    y_list.append(dataset.y)
                    edge_index_list.append(edge_index + idx_shift)
                    env_list.append(torch.ones(x.size(0)) * i)
                    idx_shift += dataset.num_nodes

            edge_index = torch.cat(edge_index_list, dim=1)
            undi_edge_index = torch.unique(edge_index, dim=1)
            undi_edge_index = remove_self_loops(undi_edge_index)[0]
            features = torch.cat(x_list, dim=0)
            labels = torch.cat(y_list, dim=0)
            env = torch.cat(env_list, dim=0)
            row,col = undi_edge_index
            edge_weight = torch.ones(len(row))
            #features = dataset.x
            num_node = features.shape[0]
            #labels = dataset.y

            train_num = 1
            train_ratio=0.5
            valid_ratio=0.25
            ind_idx = torch.cat(node_idx_list[:train_num], dim=0)
            
            idx = torch.randperm(ind_idx.size(0))
            train_idx_ind = idx[:int(idx.size(0) * train_ratio)]
            valid_idx_ind = idx[int(idx.size(0) * train_ratio): int(idx.size(0) * (train_ratio + valid_ratio))]
            test_idx_ind = idx[int(idx.size(0) * (train_ratio + valid_ratio)):]
            self.train_idx = ind_idx[train_idx_ind]
            self.val_idx = ind_idx[valid_idx_ind]
            self.test_idx = ind_idx[test_idx_ind]
            try:
                node_split_file = "./data/"+self.name+"/raw/"+self.name+"-node-splits.npy"
                split_full = np.load(node_split_file, allow_pickle=True)
                masks = dict(enumerate(split_full.flatten(), 1))[1]
            except:
                print("Execute node split, it may take a while")
                masks = {}
                train_mask, val_mask, test_mask = torch.zeros((labels.shape[0],1), dtype=torch.int), torch.zeros((labels.shape[0],1), dtype=torch.int), torch.zeros((labels.shape[0],1), dtype=torch.int)
                train_mask[self.train_idx , 0] = 1
                test_mask[self.test_idx , 0] = 1
                val_mask[self.val_idx , 0] = 1
                masks['train'] = train_mask.bool()
                masks['val'] = val_mask.bool()
                masks['test'] = test_mask.bool()
            np.save(node_split_file, masks)

        elif self.name == "reddit":
            transform = T.NormalizeFeatures()
            data_dir = "./data/"+self.name+"/raw/"
            pre_dataset = Reddit(root=data_dir, transform=transform)
            dataset = pre_dataset[0]
            edge_index = dataset.edge_index
            undi_edge_index = torch.unique(edge_index, dim=1)
            undi_edge_index = remove_self_loops(undi_edge_index)[0]
            print(undi_edge_index)
            row,col = undi_edge_index
            edge_weight = torch.ones(len(row))
            features = dataset.x
            num_node = features.shape[0]
            labels = dataset.y

        elif self.name == "twitch":
            transform = T.NormalizeFeatures()
            data_dir = "./data/"+self.name+"/raw/"
            sub_graphs = ['DE', 'PT', 'RU', 'ES', 'FR', 'EN']
            sub_graphs_num = {}
            x_list, edge_index_list, y_list = [], [], []
            node_idx_list = []
            idx_shift = 0
            for i, g in enumerate(sub_graphs):
                torch_dataset = Twitch(root=data_dir,
                               name=g, transform=transform)
                data = torch_dataset[0]
                x, edge_index, y = data.x, data.edge_index, data.y
                x_list.append(x)
                y_list.append(y)
                edge_index_list.append(edge_index + idx_shift)
                node_idx_list.append(torch.arange(data.num_nodes) + idx_shift)
                idx_shift += data.num_nodes
                sub_graphs_num[g]=data.num_nodes
            x = torch.cat(x_list, dim=0)
            y = torch.cat(y_list, dim=0)
            edge_index = torch.cat(edge_index_list, dim=1)
            undi_edge_index = torch.unique(edge_index, dim=1)
            undi_edge_index = remove_self_loops(undi_edge_index)[0]
            row,col = undi_edge_index
            edge_weight = torch.ones(len(row))
            features = x
            num_node = features.shape[0]
            labels = y
            #self.train_idx, self.val_idx, self.test_idx
            train_num = sub_graphs_num['DE']+sub_graphs_num['PT']
            val_num = sub_graphs_num['RU']+sub_graphs_num['ES']
            test_num = sub_graphs_num['FR']+sub_graphs_num['EN']
            self.train_idx = [i for i in range(train_num)]
            self.val_idx = [i+train_num for i in range(val_num)]
            self.test_idx = [i+train_num+val_num for i in range(test_num)]
            self.train_idx, self.val_idx, self.test_idx = torch.tensor(self.train_idx, dtype=torch.int), torch.tensor(self.val_idx, dtype=torch.int), torch.tensor(self.test_idx, dtype=torch.int)
            #print(self.train_idx)
            try:
                node_split_file = "./data/twitch/raw/twitch-node-splits.npy"
                split_full = np.load(node_split_file, allow_pickle=True)
                masks = dict(enumerate(split_full.flatten(), 1))[1]
            except:
                print("Execute node split, it may take a while")
                masks = {}
                train_mask, val_mask, test_mask = torch.zeros((labels.shape[0],1), dtype=torch.int), torch.zeros((labels.shape[0],1), dtype=torch.int), torch.zeros((labels.shape[0],1), dtype=torch.int)
                train_mask[self.train_idx , 0] = 1
                test_mask[self.test_idx , 0] = 1
                val_mask[self.val_idx , 0] = 1
                masks['train'] = train_mask.bool()
                masks['val'] = val_mask.bool()
                masks['test'] = test_mask.bool()
            np.save(node_split_file, masks)




        elif self.name in ("amazon-computers"):
            with np.load(self.raw_file_paths[0], allow_pickle=True) as loader:
                loader = dict(loader)
                edge_index = sp.csr_matrix((loader['adj_data'], loader['adj_indices'], loader['adj_indptr']), shape = loader['adj_shape'])
                features = sp.csr_matrix((loader['attr_data'], loader['attr_indices'], loader['attr_indptr']), shape = loader['attr_shape'])
                labels = loader.get('labels')
                
            edge_index = edge_index.tocoo()
            edge_index = coomatrix_to_torch_tensor(edge_index)
            undi_edge_index = torch.unique(edge_index, dim=1)
            undi_edge_index = remove_self_loops(undi_edge_index)[0]
            row, col = undi_edge_index
            
            edge_weight = torch.ones(len(row))
            
            features = torch.from_numpy(features.todense()).float()
            num_node = features.shape[0]
            labels = torch.from_numpy(labels).long()

        elif self.name in ("tolokers", "roman-empire", "amazon-rating", "squirrelfilterdir", "chameleonfilterdir", "actor", "texas", "cornell", "wisconsin"):
            with np.load(self.raw_file_paths[0], allow_pickle=True) as loader:
                loader = dict(loader)
                features = torch.tensor(loader['node_features'], dtype=torch.float)
                edge_index = torch.tensor(loader['edges'],dtype=torch.int64).t().contiguous()
                labels = torch.tensor(loader.get('node_labels'), dtype=torch.int64)
            
            num_node = features.shape[0]
            edge_index, _ = coalesce(edge_index, None, features.size(0), features.size(0))
            undi_edge_index = torch.unique(edge_index, dim=1)
            undi_edge_index = remove_self_loops(undi_edge_index)[0]
            
            row, col = undi_edge_index
            edge_weight = torch.ones(len(row))

        elif self.name in ("actor"):
            with open(self.raw_file_paths[0], 'r') as f:
                ori_data = f.read().split('\n')[1:-1]
                features = [[float(v) for v in r.split('\t')[1].split(',')] for r in ori_data]
                features = torch.tensor(features, dtype=torch.float)
                num_node = features.shape[0]

                labels = [int(r.split('\t')[2]) for r in ori_data]
                labels = torch.tensor(labels, dtype=torch.int64)

            with open(self.raw_file_paths[1], 'r') as f:
                ori_data = f.read().split('\n')[1:-1]
                ori_data = [[int(v) for v in r.split('\t')] for r in ori_data]
                edge_index = torch.tensor(ori_data, dtype=torch.int64).t().contiguous()
                edge_index, _ = coalesce(edge_index, None, features.size(0), features.size(0))

            undi_edge_index = torch.unique(edge_index, dim=1)
            undi_edge_index = remove_self_loops(undi_edge_index)[0]
            row, col = undi_edge_index

            edge_weight = torch.ones(len(row))

        elif self.name == "wikics":
            with open(self.raw_file_paths[0], 'r') as f:
                ori_data = json.load(f)

            features = torch.tensor(ori_data['features'], dtype=torch.float)
            labels = torch.tensor(ori_data['labels'], dtype=torch.long)
            num_node = features.shape[0]

            edges = [[(i, j) for j in js] for i, js in enumerate(ori_data['links'])]
            edges = list(chain(*edges))
            edges = np.array(edges).transpose()

            edge_index = torch.from_numpy(edges)
            undi_edge_index = torch.unique(edge_index, dim=1)
            undi_edge_index = remove_self_loops(undi_edge_index)[0]
            row, col = undi_edge_index

            edge_weight = torch.ones(len(row))

        elif self.name == "wikitalk":
            adj = sp.load_npz(self.raw_file_paths[0])
            adj_coo = adj.tocoo()
            row, col = adj_coo.row, adj_coo.col
            edge_index = np.vstack((row, col))
            edge_index = torch.from_numpy(edge_index).long()
            undi_edge_index = torch.unique(edge_index, dim=1)
            undi_edge_index = remove_self_loops(undi_edge_index)[0]
            edge_index = undi_edge_index
            row, col = edge_index
            edge_weight = torch.ones(len(row))
            edge_num_node = edge_index.max().item() + 1
            num_node = edge_num_node
            features = set_spectral_adjacency_reg_features(edge_num_node, edge_index, edge_weight, self.k)
            labels = None

        elif self.name in ("slashdot", "epinions"):
            data = []
            edge_weight = []
            edge_index = []
            node_map = {}
            with open(self.raw_file_paths[0], 'r') as f:
                for line in f:
                    x = line.strip().split(',')
                    if float(x[2]) >= 0:
                        assert len(x) == 3
                        a, b = x[0], x[1]
                        if a not in node_map:
                            node_map[a] = len(node_map)
                        if b not in node_map:
                            node_map[b] = len(node_map)
                        a, b = node_map[a], node_map[b]
                        data.append([a, b])

                        edge_weight.append(float(x[2]))

                edge_index = [[i[0], int(i[1])] for i in data]
                edge_index = torch.tensor(edge_index, dtype=torch.long)
                edge_index = edge_index.t().contiguous()
                undi_edge_index = torch.unique(edge_index, dim=1)
                undi_edge_index = remove_self_loops(undi_edge_index)[0]
                edge_index = undi_edge_index
                row, col = edge_index
                edge_weight = torch.ones(len(row))
                edge_num_node = edge_index.max().item() + 1
                num_node = edge_num_node
                features = set_spectral_adjacency_reg_features(edge_num_node, edge_index, edge_weight, self.k)
                labels = None

        g = Graph(row, col, edge_weight, num_node, x=features, y=labels)

        with open(self.processed_file_paths, 'wb') as rf:
            try:
                pkl.dump(g, rf)
            except IOError as e:
                print(e)
                exit(1)
