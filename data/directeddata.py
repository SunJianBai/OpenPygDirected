import json
import gdown
from typing import Union, List, Optional
import os.path as osp
import pandas as pd
import scipy.io
import pickle as pkl
import torch
from torch_geometric.typing import OptTensor
from torch_geometric.utils import to_scipy_sparse_matrix, is_undirected
import torch_geometric.transforms as T
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import coalesce
from torch_geometric.data import Data
import scipy.sparse as sp
import numpy as np
from ogb.nodeproppred import PygNodePropPredDataset

from torch import FloatTensor, LongTensor
from sklearn.preprocessing import StandardScaler

from data.base_data import DirGraph
from data.base_dataset import NodeDataset
from data.utils import coomatrix_to_torch_tensor, download_to, example_node_split, load_data, pkl_read_file, remove_self_loops, set_spectral_adjacency_reg_features

# from ...utils.general.node_split import node_class_split
# from ...utils.general.link_split import link_class_split
from sklearn.preprocessing import OneHotEncoder
import os

from dataset.utils.utils import even_quantile_labels
from task.utils.link import link_class_split, node_class_split

class DirectedDataset(NodeDataset):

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

    def __init__(self, args, name, root, k, node_split='official', node_split_id=0, edge_split="direction", edge_split_id=0):
        super(DirectedDataset, self).__init__(root, name, k)
        self.read_file()
        self.train_index, self.valid_index, self.test_index = example_node_split(self.data) #这里对传入的数据集进行了三个的划分

        self.node_split = node_split
        self.node_split_id = node_split_id
        self.edge_split = edge_split
        self.edge_split_id = edge_split_id
        self.cache_node_split = osp.join(self.raw_dir, "{}-node-splits".format(self.name))
        self.cache_edge_split = osp.join(self.raw_dir, "{}-edge-splits".format(self.name))
 
        if self.name in ['wikics', 'roman-empire', 'amazon-rating', 'tolokers', "squirrelfilterdir", "chameleonfilterdir", 
                         "actor", "texas", "cornell", "wisconsin", "telegram", "washington"]:
            self.official_split = self.raw_file_paths[0]  #这里是填写有无官方数据集划分的地方
        else:
            self.official_split = None
            
        if self.name == "wikics":
            self.official_split = self.raw_file_paths[0]
        else:
            self.official_split = None
        
        if self.name in ("citeseerdir"):
            if self.name not in ("wikitalk", "slashdot", "epinions"):
                self.train_idx, self.val_idx, self.test_idx, self.seed_idx, self.stopping_idx = node_class_split(name=name.lower(),     data=self.data, cache_node_split=self.cache_node_split, official_split=self.official_split, split=self.node_split, node_split_id=self.node_split_id, train_size_per_class=20, val_size=500)
        
            edge_index = self.edge_index
            self.observed_edge_idx, self.observed_edge_weight, self.train_edge_pairs_idx, self.val_edge_pairs_idx, self.test_edge_pairs_idx, self.train_edge_pairs_label, self.val_edge_pairs_label, self.test_edge_pairs_label\
            = link_class_split(edge_index=edge_index, A=self.adj,
                        cache_edge_split=self.cache_edge_split, 
                        task=self.edge_split, edge_split_id=self.edge_split_id,
                        prob_val=0.15, prob_test=0.05, )    # 这里的link_class_split影响了self.train_edge_pairs_idx，从而影响了ComLogisticRegression中的query_edges，进而影响forward中if语句的执行
            self.num_node_classes = self.nb_classes
            if edge_split in ("existence", "direction", "sign"):
                self.num_edge_classes = 2
            elif edge_split in ("three_class_digraph"):
                self.num_edge_classes = 3
            else:
                self.num_edge_classes = None

        # 由此
        # if self.name not in ("wikitalk", "slashdot", "epinions"):
        #     if name in ("cora", "citeseer", "pubmed", "twitch"):
        #         file_name = "./data/"+self.name+"/raw/"+self.name+"-node-splits.npy"
        #         if osp.exists(file_name):
        #             self.train_idx, self.val_idx, self.test_idx, self.seed_idx, self.stopping_idx = \
        #                 node_class_split(name=name.lower(), data=self.data, cache_node_split=self.cache_node_split,
        #                                  official_split=self.official_split, split=self.node_split,
        #                                  node_split_id=self.node_split_id, train_size_per_class=20, val_size=500)
        #     else:
        #         self.train_idx, self.val_idx, self.test_idx, self.seed_idx, self.stopping_idx = \
        #         node_class_split(name=name.lower(), data=self.data, cache_node_split=self.cache_node_split,
        #                          official_split=self.official_split, split=self.node_split,
        #                          node_split_id=self.node_split_id, train_size_per_class=20, val_size=500)
        # 到此

        # edge_index = torch.from_numpy(np.vstack((self.edge.row.numpy(), self.edge.col.numpy()))).long()
        # self.edge_index = edge_index
        # 由此
        # if self.name not in ("cora", "citeseer", "pubmed", "twitch", "IMDB", "flickr", "reddit"):
        #     self.observed_edge_idx, self.observed_edge_weight, self.train_edge_pairs_idx, self.val_edge_pairs_idx, \
        #     self.test_edge_pairs_idx, self.train_edge_pairs_label, self.val_edge_pairs_label, self.test_edge_pairs_label = \
        #         link_class_split(edge_index=edge_index, A=self.edge.sparse_matrix,
        #                      cache_edge_split=self.cache_edge_split, task=self.edge_split,
        #                      edge_split_id=self.edge_split_id, prob_val=0.15, prob_test=0.05, )
        # self.num_node_classes = self.num_classes
        # if edge_split in ("existence", "direction", "sign"):
        #     self.num_edge_classes = 2
        # elif edge_split in ("three_class_digraph"):
        #     self.num_edge_classes = 3
        # elif edge_split in ("four_class_signed_digraph"):
        #     self.num_edge_classes = 4
        # elif edge_split in ("five_class_signed_digraph"):
        #     self.num_edge_classes = 5
        # else:
        #     self.num_edge_classes = None
        # 到此
        # if args.heterophily and self.name not in ("wikitalk", "slashdot", "epinions"):
        #     self.edge_homophily = edge_homophily(self.adj, self.y)
        #     self.node_homophily = node_homophily(self.adj, self.y)
        #     self.linkx_homophily = linkx_homophily(self.adj, self.y)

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
            'wisconsin': 'wisconsin.npz',
            'squirrelfilterdir':'squirrel_filtered_directed.npz',
            'chameleonfilterdir':'chameleon_filtered_directed.npz',
            'actor': 'actor.npz',
            'roman-empire':'roman_empire.npz',
            'amazon-rating':'amazon_ratings.npz',
            'blog' : 'blog.npz', 
            'telegram' : 'telegram_adj.npz',
            'washington' : 'adj.npz',
            'arxiv_year':'arxiv-year-splits.npy' ,#夏佳琦添加的
            'genius':'data.mat',#夏佳琦添加的
            'wikitalk':'wikitalk.npz',
            'am_computer' :'amazon_electronics_computers.npz',
            'migration' : 'migration.npz',
            'tolokers' : 'tolokers.npz',
            'am_photo' : 'amazon_electronics_photo.npz',
            'cora_full' : 'cora_full.npz',
            'wiki' : 'wiki.npz',
            'amazon_rating' : 'amazon_ratings.npy',           
            'wikics': 'data.json',
            "pokec":"pokec.mat",
            "snap_patents": "snap_patents.mat"
        }
        if self.name in (
            "coraml", "citeseerdir", "slashdot", "epinions", "amazon-computers", "tolokers", 
            "roman-empire", "amazon-rating", "squirrelfilterdir", "chameleonfilterdir", "actor",
            "texas",  "wisconsin", 'telegram', 'washington','wikitalk',
            "am_computer", "migration", "am_photo", "cora_full",'tolokers','arxiv_year','genius',
            "pokec", "snap_patents" ,'blog','amazon_rating'):
            filename = dataset_name[self.name]
            return [osp.join(self.raw_dir, filename)]

        elif self.name == "wikics":
            filenames = ["data.json", "metadata.json", "statistics.json"]
            return [osp.join(self.raw_dir, filename) for filename in filenames]

        elif self.name in ("cora", "pubmed", "twitch", "IMDB", "flickr", "reddit","cornell",'lead_lag'):
            return self.raw_dir
        
        elif self.name == "ogbn_arxiv":
            return [osp.join(self.raw_dir, '')]
        
        elif self.name == "mutag":
            filenames = ["MUTAG_A.txt", "MUTAG_edgr_labels.txt", "MUTAG_graph_indicator.txt","MUTAG_graph_labels.txt","MUTAG_node_labels.txt"]
            return [osp.join(self.raw_dir, filename) for filename in filenames]
        elif self.name == "washington":
            filenames = ["adj.npz", "labels.csv", "features.npz", "idx_test.csv", "idx_train.csv", "idx_valid.csv", "washington.cites", "washington.content"]
            return [osp.join(self.raw_dir, filename) for filename in filenames]
        
        elif self.name == "telegram":
            filenames = ["telegram_adj.npz", "telegram_labels.npy"]
            return [osp.join(self.raw_dir, filename) for filename in filenames]
        elif self.name =="lead_lag":
            year_files = [
            {
                "year": year,  # 年份（目录名）
                "files": [
                    osp.join(self.raw_dir, year, file)  # 每个文件的完整路径
                    for file in os.listdir(osp.join(self.raw_dir, year))  # 列出年份目录中的所有文件
                    if osp.isfile(osp.join(self.raw_dir, year, file))  # 确保是文件
                ]
            }
            for year in os.listdir(self.raw_dir)
            if osp.isdir(osp.join(self.raw_dir, year))  # 确保是目录
            ]
            return year_files
            

    @property
    def processed_file_paths(self):
        return osp.join(self.processed_dir, f"{self.name}.dirgraph")
        # 这里的self.processed_dir就是配置文件里的dataset_path + dataset_name/processed，也即/home/ai/jyhan/benchmark/OpenPygDirected/dataset/dataset_name/processed

    def read_file(self):
        self.data = pkl_read_file(self.processed_file_paths)
        
        # self.edge = self.data.edge
        # self.node = self.data.node
        self.adj = self.data.adj
        # self.features = self.data.features#<class 'scipy.sparse._lil.lil_matrix'>
        if isinstance(self.data.features, torch.Tensor):
            self.features = self.data.features.float()
        elif isinstance(self.data.features, np.ndarray):
            self.features = torch.tensor(self.data.features, dtype=torch.float)
        else:
            self.features = torch.tensor(self.data.features.toarray(), dtype=torch.float)
        if isinstance(self.data.labels, torch.Tensor):
            self.labels = self.data.labels.long()
        else:
            self.labels = torch.tensor(self.data.labels, dtype=torch.long)
        # self.labels = self.data.labels#tensor
        # self.onehot_labels = self.data.onehot_labels#<class 'numpy.ndarray'>
        self.onehot_labels = self.data.onehot_labels.clone().detach()
        self.nb_nodes = self.data.nb_nodes#int
        self.nb_classes = self.data.nb_classes#int
        self.edge_index = self.data.edge_index#<class 'numpy.ndarray'>
        # self.edge_index = self.data.edge_index.clone().detach()
        self.edge_weight = self.data.edge_weight#<class 'numpy.ndarray'>
        # self.edge_weight = self.data.edge_weight.clone().detach()

    def download(self):
        dataset_drive_url = {
            'coraml': 'https://github.com/SherylHYX/pytorch_geometric_signed_directed/raw/main/datasets/cora_ml.npz',
            'citeseerdir': 'https://github.com/SherylHYX/pytorch_geometric_signed_directed/raw/main/datasets/citeseer.npz',
            'wikitalk': 'https://github.com/SherylHYX/pytorch_geometric_signed_directed/tree/main/datasets/wikitalk.npz',
            'wikics': 'https://github.com/pmernyei/wiki-cs-dataset/raw/master/dataset',
            'slashdot': 'https://github.com/SherylHYX/pytorch_geometric_signed_directed/tree/main/datasets/slashdot.csv',
            'epinions': 'https://github.com/SherylHYX/pytorch_geometric_signed_directed/tree/main/datasets/epinions.csv',
            'snap_patents': 'https://drive.google.com/uc?id=1ldh23TSY1PwXia6dU0MYcpyEgX-w3Hia',
            'pokec': 'https://drive.google.com/uc?id=1dNs5E7BrWJbgcHeQ_zuy5Ozp2tRCWG0y',
            'roman-empire':'https://github.com/yandex-research/heterophilous-graphs/raw/refs/heads/main/data/roman_empire.npz',
            'cornell': {
            'adj.npz': 'https://github.com/hazdzz/mgc_v2/raw/c1e435469e0f30c909809a2598851e282bf10d5e/data/cornell/adj.npz',
            'cornell.cites': 'https://github.com/hazdzz/mgc_v2/raw/refs/heads/main/data/cornell/cornell.cites',
            'cornell.content': 'https://github.com/hazdzz/mgc_v2/raw/refs/heads/main/data/cornell/cornell.content',
            'features.npz': 'https://github.com/hazdzz/mgc_v2/raw/refs/heads/main/data/cornell/features.npz',
            'idx_test.csv': 'https://github.com/hazdzz/mgc_v2/raw/refs/heads/main/data/cornell/idx_test.csv',
            'idx_train.csv': 'https://github.com/hazdzz/mgc_v2/raw/refs/heads/main/data/cornell/idx_train.csv',
            'idx_valid.csv': 'https://github.com/hazdzz/mgc_v2/raw/refs/heads/main/data/cornell/idx_valid.csv',
            'labels.csv': 'https://github.com/hazdzz/mgc_v2/raw/refs/heads/main/data/cornell/labels.csv'
            },
            'blog':'https://github.com/SherylHYX/DIGRAC_Directed_Clustering/raw/refs/heads/main/data/blog/adj.npz',
            'lead-lag':'',
            'washington': 'https://github.com/hazdzz/mgc_v2/tree/main/data/washington',
            'telegram': 'https://github.com/matthew-hirn/magnet/tree/main/dataset/data/tmp/telegram',
            'mutag':'https://www.chrsmrrs.com/graphkerneldatasets/MUTAG.zip',
            'amazon_rating':'',
            'texas':'https://github.com/matthew-hirn/magnet/tree/main/dataset/data/tmp/texas',
            'wisconsin':'https://github.com/matthew-hirn/magnet/tree/main/dataset/data/tmp/wisconsin',
            'wiki':'https://drive.usercontent.google.com/download?id=1toPtUrT-Ihirq5nub6WFpNpwVvG2dAow&export=download&authuser=0',
            'am_computer': 'https://github.com/shchur/gnn-benchmark/raw/master/data/npz/amazon_electronics_computers.npz',
            'am_photo': 'https://github.com/shchur/gnn-benchmark/raw/master/data/npz/amazon_electronics_photo.npz',
            'cora_full': 'https://github.com/shchur/gnn-benchmark/raw/master/data/npz/cora_full.npz',
            'migration': 'https://github.com/SherylHYX/DIGRAC_Directed_Clustering/raw/main/data/migration/adj.npz',
            'chameleonfilterdir': 'https://github.com/seijimaekawa/A2DUG/blob/main/dataset/chameleon_filtered_directed.npz',
            'squirrelfilterdir': 'https://github.com/seijimaekawa/A2DUG/blob/main/dataset/squirrel_filtered_directed.npz'
        }
        file_url = dataset_drive_url[self.name]
        file_path = self.raw_file_paths[0]

        if os.path.exists(file_path):
            print(f"File {file_path} already exists. Skipping download.")
            return

        print(f"Downloading {self.name} dataset from {file_url} to {file_path}")

        if self.name in ("coraml", "citeseerdir", "wikitalk", "slashdot", "epinions"):
            download_to(file_url, file_path)

        elif self.name in ("wikics", "washington", "telegram",'am_computer','am_photo','cora_full'):
            for i, filename in enumerate(self.raw_file_paths):
                if os.path.exists(filename):
                    print(f"File {filename} already exists. Skipping download.")
                    continue
                print(f"Downloading {file_url}/{filename.split('/')[-1]} to {filename}")
                download_to(file_url + f"/{filename.split('/')[-1]}", filename)
        elif self.name == "migration":
            migration_path = os.path.join(self.raw_dir, "migration.npz")
            if os.path.exists(migration_path):
                print(f"File {migration_path} already exists. Skipping download.")
                return
            temp_path = os.path.join(self.raw_dir, "adj.npz")
            download_to(file_url, temp_path)
            os.rename(temp_path, migration_path)
            print(f"✅ Renamed adj.npz to migration.npz")
        elif self.name in ("snap_patents", "pokec"):
            try:
                gdown.download(file_url, file_path, quiet=False)
                print(f"✅ Successfully downloaded {self.name} dataset to {file_path}")
            except Exception as e:
                print(f"❌ Failed to download {self.name}: {e}")
                exit(1)
        # 处理 OGB 数据集
        elif self.name in ("ogbn-arxiv", "ogbn-papers100M"):
            raw_dir = os.path.join(self.raw_dir, "raw")

            # 根据数据集类型检查是否已下载
            if self.name == "ogbn-papers100M":
                # 检查 key 文件
                if os.path.exists(os.path.join(raw_dir, "data.npz")) and os.path.exists(os.path.join(raw_dir, "node-label.npz")):
                    print(f"File {self.name} dataset already exists in {raw_dir}. Skipping download.")
                    return

            elif self.name == "ogbn-arxiv":
                required_files = [
                    "edge.csv.gz", "node-feat.csv.gz", "node-label.csv.gz",
                    "node_year.csv.gz", "num-edge-list.csv.gz", "num-node-list.csv.gz"
                ]
                if all(os.path.exists(os.path.join(raw_dir, f)) for f in required_files):
                    print(f"File {self.name} dataset already exists in {raw_dir}. Skipping download.")
                    return

            print(f"Downloading {self.name} dataset using OGB downloader...")
            dataset = PygNodePropPredDataset(name=self.name, root=self.raw_dir)

            print(f"✅ Successfully downloaded {self.name} dataset to {raw_dir}")
#        elif self.name == "wikics":
#            print(file_url + "/data.json", self.raw_file_paths[0])
#            print("Download:{} to {}".format(file_url + "/metadata.json", self.raw_file_paths[1]))
#           download_to(file_url + "/metadata.json", self.raw_file_paths[1])
#           print("Download:{} to {}".format(file_url + "/statistics.json", self.raw_file_paths[2]))
#            download_to(file_url + "/statistics.json", self.raw_file_paths[2])

    def process(self):
        print("processing...")
        #根据数据集原始数据的格式读取数据，并获得创建dirgraph所需数据，如果某些数据无法通过原始数据转化则赋值为空
        #x=0删了就行
        
        #夏佳琪
        if self.name == "coraml":
            # 路径提取
            path = osp.join(self.raw_dir, 'cora_ml .npz')
            data = np.load(path)
            # 提取邻接矩阵信息
            adj_indices = data['adj_indices']
            adj_indptr = data['adj_indptr']
            adj_data = data['adj_data']
            adj_shape = tuple(data['adj_shape'])
            
            #构建稀疏邻接矩阵
            adj = sp.csr_matrix((adj_data, adj_indices, adj_indptr), shape=adj_shape)
            
            #提取节点特征
            attr_indices = data['attr_indices']
            attr_indptr = data['attr_indptr']
            attr_data = data['attr_data']
            attr_shape = tuple(data['attr_shape'])
            
            # 构建稀疏节点特征矩阵
            features = sp.csr_matrix((attr_data, attr_indices, attr_indptr), shape=attr_shape)
            
            #提取节点标签
            labels = data['labels']
            
            #转换邻接矩阵为COO格式(方便提取row和col)
            adj_coo = adj.tocoo()
            row = adj_coo.row
            col = adj_coo.col
            edge_weight = adj_coo.data
            edge_index = np.vstack((row, col))
            
            #提取图的其他信息
            nb_nodes = adj.shape[0]
            nb_classes = len(np.unique(labels))
            onehot_labels = np.eye(nb_classes)[labels]
                                               
        elif self.name == "arxiv_year":  
            path = osp.join(self.raw_dir, 'arxiv-year-splits.npy')  
            data = np.load(path, allow_pickle=True)

            # 根据数据结构解析
            if isinstance(data, dict):
                row = data.get('row', None)
                col = data.get('col', None)
                edge_weight = data.get('edge_weight', None)
                features = data.get('features', None)
                labels = data.get('labels', None)
            elif isinstance(data, (np.ndarray, list)):
                if isinstance(data[0], tuple):
                    row, col, edge_weight, features, labels = zip(*data)
                elif isinstance(data[0], dict):
                    row = [item.get('row', None) for item in data]
                    col = [item.get('col', None) for item in data]
                    edge_weight = [item.get('edge_weight', None) for item in data]
                    features = [item.get('features', None) for item in data]
                    labels = [item.get('labels', None) for item in data]
                else:
                    raise ValueError("Unsupported data format in .npy file")
            else:
                raise ValueError("Unsupported data format in .npy file")

            # 转换为 NumPy 数组
            features = np.array(features) if features is not None else None
            labels = np.array(labels) if labels is not None else None

            # 检查 features 是否有效
            if features is None or len(features) == 0:
                print("Warning: features is None or empty. Replacing with zero matrix.")
                features = np.zeros((nb_nodes, 1), dtype=np.float32)  # 默认用零矩阵代替
            elif len(features.shape) == 1:
                print("Warning: features is 1D array. Reshaping to 2D array.")
                features = features.reshape(-1, 1)  # 将一维数组转换为二维数组

            # 处理标签
            if labels is not None:
                # 检查是否有 None 或 np.nan 值
                labels = np.array(labels)
                if np.any(labels == None) or np.any(np.isnan(labels)):
                    print("Warning: Detected None or NaN in labels. Replacing with -1.")
                    # 将 None 和 NaN 替换为 -1（或其他合适的默认值）
                    labels = np.array([label if label is not None and not np.isnan(label) else -1 for label in labels])
                nb_classes = len(np.unique(labels))
            else:
                nb_classes = 0

            # 计算节点数
            nb_nodes = len(features) if features is not None else max(row) + 1

            # 检查 row 和 col 是否包含 None 或 NaN
            row = np.array(row)
            col = np.array(col)

            if np.any(row == None) or np.any(np.isnan(row)):
                print("Warning: Detected None or NaN in row. Replacing with 0.")
                row = np.array([r if r is not None and not np.isnan(r) else 0 for r in row])

            if np.any(col == None) or np.any(np.isnan(col)):
                print("Warning: Detected None or NaN in col. Replacing with 0.")
                col = np.array([c if c is not None and not np.isnan(c) else 0 for c in col])

            # 构建稀疏邻接矩阵
            adj = sp.coo_matrix(
                (edge_weight if edge_weight is not None else np.ones(len(row)), (row, col)),
                shape=(nb_nodes, nb_nodes),
                dtype=np.float32
            )

            # 构建边索引
            edge_index = np.vstack((row, col))

            # 转换标签为 one-hot 格式
            onehot_labels = np.eye(nb_classes)[labels] if labels is not None else None


        
        elif self.name == "roman-empire":  
            # 加载npz文件
            path = osp.join(self.raw_dir, 'roman_empire.npz')
            data = np.load(path)    
            
            # 提取数据
            node_features = data['node_features']  # 节点特征
            node_labels = data['node_labels']      # 节点标签
            edges = data['edges']                  # 边索引
            train_masks = data['train_masks']      # 训练集掩码
            val_masks = data['val_masks']          # 验证集掩码
            test_masks = data['test_masks']        # 测试集掩码
            
            # 提取row和col
            row = edges[:, 0]
            col = edges[:, 1]
            
            # 边权重（默认设置为 1）
            edge_weight = np.ones(edges.shape[0], dtype=np.float32)
            
            # 转换为 PyTorch 张量
            edge_index = torch.tensor(edges.T, dtype=torch.long)
    
            # 节点数量和类别数量
            nb_nodes = node_features.shape[0]
            nb_classes = len(np.unique(node_labels))

            # 转换节点特征和标签为 PyTorch 张量
            features = torch.tensor(node_features, dtype=torch.float32)
            labels = torch.tensor(node_labels, dtype=torch.long)

            # 独热编码标签
            onehot_labels = torch.nn.functional.one_hot(labels, num_classes=nb_classes).float()

            # 构造稀疏邻接矩阵
            adj = sp.coo_matrix((edge_weight, (row, col)), shape=(nb_nodes, nb_nodes)).tocsr()

            # 转换 train_masks, val_masks, test_masks 为 PyTorch 张量
            train_masks = torch.tensor(train_masks, dtype=torch.bool)
            val_masks = torch.tensor(val_masks, dtype=torch.bool)
            test_masks = torch.tensor(test_masks, dtype=torch.bool)

        elif self.name == "genius":  
            # 加载 .mat 文件
            path = osp.join(self.raw_dir, 'data.mat')
            data = scipy.io.loadmat(path)

            # 提取字段
            edge_index = data['edge_index']  # 边索引 (2xE)
            features = data['node_feat']    # 节点特征 (NxF)
            labels = data['label'].flatten()  # 节点或图标签 (1D 数组)
            nb_nodes = int(data['num_nodes'][0][0])  # 节点数量

            # 解析 edge_index 为 row 和 col
            row = edge_index[0]  # 边的起点
            col = edge_index[1]  # 边的终点

            # 假设边权重为 1（如果没有提供边权重）
            edge_weight = np.ones(edge_index.shape[1])

            # 计算标签类别数
            nb_classes = len(np.unique(labels))

            # 构造 one-hot 编码的标签
            onehot_labels = np.eye(nb_classes)[labels]   
            adj =sp.coo_matrix((edge_weight, (row, col)), shape=(nb_nodes, nb_nodes)) 
        elif self.name == "cornell":
             # 1. 构建稀疏矩阵（获得nb_nodes, adj）
            path_adj = osp.join(self.raw_dir, 'adj.npz')
            file = np.load(path_adj)
            indices = file['indices']
            indptr = file['indptr']
            shape = file['shape']
            data = file['data']
            adj = sp.csc_matrix((data, indices, indptr), shape=shape)   # 由file['format']可知存储格式为csc
            nb_nodes = adj.shape[0]  # 节点数
            
            # 2.构建节点标签信息（获得nb_classes, labels, onehot_labels）
            path_labels = osp.join(self.raw_dir, 'labels.csv')
            labels = torch.from_numpy(np.loadtxt(path_labels, delimiter=",")).to(torch.long)
            nb_classes = np.size(np.unique(labels))
            onehot_labels = torch.nn.functional.one_hot(labels, num_classes=nb_classes)
            
            # 2. 提取边信息并转换为PyTorch张量（获得row, col, edge_weight, edge_index）
            row, col = adj.nonzero()  # 非零元素的行和列索引
            weights = adj.data  # 边的权重
            edge_index = torch.tensor([row, col], dtype=torch.long)  # 边索引 [2, num_edges]
            edge_weight = torch.tensor(weights, dtype=torch.float)  # 边的权重

            # 3. 获取节点特征（获得features）
            path_adj = osp.join(self.raw_dir, 'features.npz')
            file = np.load(path_adj)
            indices = file['indices']
            indptr = file['indptr']
            shape = file['shape']
            data = file['data']
            features = sp.csc_matrix((data, indices, indptr), shape=shape)
        
        elif self.name == 'blog':
            path = self.raw_file_paths[0]
            data = np.load(path, allow_pickle=True)

            indices = data['indices']
            indptr = data['indptr']
            shape = data['shape']
            values = data['data']
            adj = sp.csr_matrix((values, indices, indptr), shape=shape)

            # 从稀疏矩阵中提取边信息
            row, col = adj.nonzero()
            edge_weight = adj.data

            # 构建 edge_index 并转换为 tensor
            edge_index = np.vstack((row, col))
            edge_index = torch.LongTensor(edge_index)  # ✅ 修复错误

            nb_nodes = int(shape[0])
            nb_classes = 1
            features = torch.zeros((nb_nodes, 1), dtype=torch.float)
            labels = torch.zeros((nb_nodes), dtype=torch.long)
            onehot_labels = torch.zeros((nb_nodes, nb_classes), dtype=torch.float).scatter_(1, labels.view(-1, 1), 1)
        
        elif self.name == 'wikitalk':
            path = self.raw_file_paths[0]
            data = np.load(path,allow_pickle = True)
            
            indices = data['indices']
            indptr = data['indptr']
            shape = data['shape']
            values = data['data']
            adj = sp.csr_matrix((values,indices,indptr),shape=shape)
            
            # 从稀疏矩阵中提取边信息
            row,col = adj.nonzero()
            edge_weight = adj.data
            # 构建 edge_index
            edge_index = np.vstack((row,col))
            nb_nodes = int(shape[0])
            nb_classes = 1
            features = torch.zeros((nb_nodes,1), dtype=torch.float)
            labels = torch.zeros((nb_nodes), dtype=torch.long)
            onehot_labels = torch.zeros((nb_nodes, nb_classes),dtype=torch.float).scatter_(1, labels.view(-1,1),1)
        
        elif self.name == 'lead_lag':
            year_files = self.raw_file_paths()
            for year_data in year_files:
                year = year_data['year']
                files = year_data['files']
                print(f"Processing data for year: {year}")
                # 初始化变量
                adj = None
                labels = None 
                trials_data = None
                
                # 遍历每个文件
                for file_path in files:
                    if file_path.endwith('adj.npz'):
                        adj = sp.load_npz(file_path)
                    elif file_path.endwith('labels.npy'):
                        labels = np.load(file_path)
                    elif file_path.endswith(".pk"):
                        # 读取 trials 文件
                        with open(file_path, "rb") as f:
                            trials_data = pkl.load(f)
                if adj is not None:
                    row, col = adj.nonzero()
                    edge_weight = adj.data
                    edge_index = np.vstack((row, col))
                if labels is not None:
                    nb_nodes = adj.shape[0] if adj is not None else len(labels)
                    nb_classes = len(np.unique(labels))
                    onehot_labels = np.eye(nb_classes)[labels]
                
                if trials_data is not None:
                    print(f"  Trials data loaded: {type(trials_data)}")

                # 如果缺少某些文件，警告用户
                if adj is None:
                    print(f"  Warning: Adjacency matrix not found for year {year}")
                if labels is None:
                    print(f"  Warning: Labels not found for year {year}")
                if trials_data is None:
                    print(f"  Warning: Trials data not found for year {year}")

                print(f"Finished processing data for year: {year}\n")
                
                g = DirGraph(row, col, edge_weight, edge_index, nb_nodes, nb_classes, features, labels, onehot_labels, adj)
                processed_year_dir = osp.join(self.processed_dir, year)
                os.makedirs(processed_year_dir, exist_ok=True)
                with open(self.processed_file_paths, "wb") as f:
                    try:
                        pkl.dump(g, f)
                        print(f"Saved processed data for year {year} to {self.processed_file_path}")
                    except IOError as e:
                        print(f"Error saving processed data for year {year}: {e}")
                        exit(1)
                # 加载
        #孙健柏    
        elif self.name == "cora_full":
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
            labels = torch.from_numpy(labels).long()


            nb_nodes = features.shape[0]
            nb_classes = labels.max().item() + 1
            onehot_labels = torch.zeros(nb_nodes, nb_classes).scatter_(1, labels.view(-1, 1), 1)
            adj = sp.csr_matrix((edge_weight, (row, col)), shape=(nb_nodes, nb_nodes))

        elif self.name == "tolokers":
            with np.load(self.raw_file_paths[0], allow_pickle=True) as loader:
                # print("Available keys:", loader.keys())
                # for key in loader.keys():
                #     print(f"{key}: {loader[key].shape}, dtype={loader[key].dtype}")
                loader = dict(loader)
                features = torch.tensor(loader['node_features'], dtype=torch.float)
                edge_index = torch.tensor(loader['edges'],dtype=torch.int64).t().contiguous()
                labels = torch.tensor(loader.get('node_labels'), dtype=torch.int64)
                
            edge_index, _ = coalesce(edge_index, None, features.size(0), features.size(0))
            undi_edge_index = torch.unique(edge_index, dim=1)
            undi_edge_index = remove_self_loops(undi_edge_index)[0]
            
            row, col = undi_edge_index
            edge_weight = torch.ones(len(row))
            
            nb_nodes = features.shape[0]
            nb_classes = labels.max().item() + 1
            onehot_labels = torch.zeros(nb_nodes, nb_classes).scatter_(1, labels.view(-1, 1), 1)
            adj = sp.csr_matrix((edge_weight, (row, col)), shape=(nb_nodes, nb_nodes))

        elif self.name == "migration":
            with np.load(self.raw_file_paths[0], allow_pickle=True) as loader:
                loader = dict(loader)
                adj_matrix = sp.csr_matrix((loader["data"], loader["indices"], loader["indptr"]), shape=loader["shape"]).tocoo()

            edge_index = torch.tensor(np.vstack((adj_matrix.row, adj_matrix.col)), dtype=torch.long)
            edge_weight = torch.tensor(adj_matrix.data, dtype=torch.float)

            edge_index, edge_weight = remove_self_loops(edge_index, edge_weight)
            row = edge_index[0]
            col = edge_index[1]
            nb_nodes = adj_matrix.shape[0]  # 节点数量

            #原始数据没有特征和标签
            nb_classes = 1
            features = torch.zeros((nb_nodes, 1), dtype=torch.float)
            labels = torch.zeros((nb_nodes,), dtype=torch.long)  # 设所有节点类别为 0
            onehot_labels = torch.zeros((nb_nodes, nb_classes), dtype=torch.float).scatter_(1, labels.view(-1, 1), 1)

        elif self.name == "am_computer":
            with np.load(self.raw_file_paths[0], allow_pickle=True) as loader:
                # for key in loader.keys():
                #     print(f"{key}: {loader[key].shape}, dtype={loader[key].dtype}")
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
            labels = torch.from_numpy(labels).long()


            nb_nodes = features.shape[0]
            nb_classes = labels.max().item() + 1
            onehot_labels = torch.zeros(nb_nodes, nb_classes).scatter_(1, labels.view(-1, 1), 1)
            adj = sp.csr_matrix((edge_weight, (row, col)), shape=(nb_nodes, nb_nodes))

        elif self.name == "am_photo":
            with np.load(self.raw_file_paths[0], allow_pickle=True) as loader:
                print("Available keys:", loader.keys())  # 输出所有键
                for key in loader.keys():
                    print(f"{key}: {loader[key].shape}, dtype={loader[key].dtype}")

                loader = dict(loader)

                # 处理邻接矩阵 (Adjacency Matrix)
                edge_index = sp.csr_matrix(
                    (loader['adj_data'], loader['adj_indices'], loader['adj_indptr']),
                    shape=loader['adj_shape']
                ).tocoo()
                edge_index = coomatrix_to_torch_tensor(edge_index)
                
                # 去重边 & 去掉自环
                undi_edge_index = torch.unique(edge_index, dim=1)
                undi_edge_index = remove_self_loops(undi_edge_index)[0]
                row, col = undi_edge_index

                # 处理特征矩阵 (Feature Matrix)
                features = sp.csr_matrix(
                    (loader['attr_data'], loader['attr_indices'], loader['attr_indptr']),
                    shape=loader['attr_shape']
                )
                features = torch.from_numpy(features.todense()).float()

                # 处理标签 (Labels)
                labels = torch.from_numpy(loader['labels']).long()

            # 计算图的基本信息
            nb_nodes = features.shape[0]  # 节点数
            nb_classes = 8  # 由 `class_names` 推测类别数
            edge_weight = torch.ones(len(row))  # 统一权重为1

            # 生成 one-hot 编码的标签
            onehot_labels = torch.zeros(nb_nodes, nb_classes).scatter_(1, labels.view(-1, 1), 1)

            # 构造邻接矩阵
            adj = sp.csr_matrix((edge_weight, (row, col)), shape=(nb_nodes, nb_nodes))

        elif self.name == "ogbn_arxiv":
            # 设置数据集路径
            dataset_dir = self.raw_file_paths[0]

            # 获取所有文件
            print("原始数据文件列表：")
            file_list = os.listdir(dataset_dir)
            for file in file_list:
                print("-", file)
                
            # 读取边数据（有向图）
            edge_path = os.path.join(dataset_dir, "edge.csv.gz")
            edges = pd.read_csv(edge_path, compression="gzip", header=None)

            # 提取边的起点和终点
            row, col = edges[0].values, edges[1].values
            
            # 读取节点特征
            node_feat_path = os.path.join(dataset_dir, "node-feat.csv.gz")
            features = np.loadtxt(node_feat_path, delimiter=",")
            
            # 读取节点标签
            node_label_path = os.path.join(dataset_dir, "node-label.csv.gz")
            labels = np.loadtxt(node_label_path, delimiter=",", dtype=int)

            # 转换为 PyTorch 张量
            features = torch.tensor(features, dtype=torch.float)
            labels = torch.tensor(labels, dtype=torch.long)

            # 计算边权重
            edge_index = torch.tensor([row, col], dtype=torch.long)
            edge_weight = torch.ones(edge_index.shape[1], dtype=torch.float)

            # 去除自环
            undi_edge_index = remove_self_loops(edge_index)[0]
            row, col = undi_edge_index

            # 计算节点数和类别数
            nb_nodes = features.shape[0]
            nb_classes = labels.max().item() + 1

            # 转换为 one-hot 编码
            onehot_labels = torch.zeros(nb_nodes, nb_classes).scatter_(1, labels.view(-1, 1), 1)

            # 计算邻接矩阵
            adj = sp.csr_matrix((edge_weight.numpy(), (row.numpy(), col.numpy())), shape=(nb_nodes, nb_nodes))
        
        elif self.name == "pokec":  # https://drive.google.com/file/d/1dNs5E7BrWJbgcHeQ_zuy5Ozp2tRCWG0y/view
            # 加载 .mat 文件
            path = self.raw_file_paths[0]
            data = scipy.io.loadmat(path)

            # 提取字段
            edge_index = data['edge_index']  # 边索引 (2xE)
            features = data['node_feat']    # 节点特征 (NxF)
            labels = data['label'].flatten()  # 节点或图标签 (1D 数组)
            nb_nodes = int(data['num_nodes'][0][0])  # 节点数量

            # 解析 edge_index 为 row 和 col
            row = edge_index[0]  # 边的起点
            col = edge_index[1]  # 边的终点

            # 假设边权重为 1（如果没有提供边权重）
            edge_weight = np.ones(edge_index.shape[1])

            # 计算标签类别数
            nb_classes = len(np.unique(labels))

            # 构造 one-hot 编码的标签
            onehot_labels = np.eye(nb_classes)[labels]   
            adj =sp.coo_matrix((edge_weight, (row, col)), shape=(nb_nodes, nb_nodes))
            
        elif self.name == "snap_patents":  # https://drive.google.com/file/d/1ldh23TSY1PwXia6dU0MYcpyEgX-w3Hia/view
            # **加载数据**
            mat_file = self.raw_file_paths[0]
            fulldata = scipy.io.loadmat(mat_file)

            # **打印数据**
            print("原始数据列表：")
            for key, value in fulldata.items():
                if key.startswith("__"):
                    continue
                print(f"{key}: {value.shape}, dtype={value.dtype}")

            # **加载节点和边信息**
            edge_index = torch.tensor(fulldata['edge_index'], dtype=torch.long)
            features = torch.tensor(fulldata['node_feat'].todense(), dtype=torch.float)
            nb_nodes = int(fulldata['num_nodes'].squeeze())  # ✅ 确保 nb_nodes 是整数
            nb_classes = 5

            # **转换 row, col, edge_weight**
            row = edge_index[0].cpu().numpy().astype(np.int64)
            col = edge_index[1].cpu().numpy().astype(np.int64)
            edge_weight = np.ones_like(row, dtype=np.float32)  # ✅ 确保 `edge_weight` 长度和 row/col 相同，且是 float32

            # **检查 row, col, edge_weight 长度**
            print(f"row: {len(row)}, col: {len(col)}, edge_weight: {len(edge_weight)}")

            # **创建稀疏矩阵**
            adj = sp.csc_matrix((edge_weight, (row, col)), shape=(nb_nodes, nb_nodes))

            # **处理 labels**
            years = fulldata['years'].flatten()
            labels = even_quantile_labels(years, nb_classes, verbose=False)
            labels = torch.tensor(labels, dtype=torch.long)

            # **修正 onehot_labels**
            onehot_labels = torch.zeros(nb_nodes, nb_classes).scatter_(1, labels.view(-1, 1), 1)

        elif self.name == "ogbn-papers100M":
            x=0
            
        #齐锴
        elif self.name == "amazon_rating":
            data = np.load('dataset/amazon_rating/raw/amazon_rating.npz')
            features = data['node_features']
            labels = data['node_labels']
            edges = data['edges']

            row = torch.tensor(edges[:, 0], dtype=torch.long)
            col = torch.tensor(edges[:, 1], dtype=torch.long)


            edge_weight = torch.ones(len(edges), dtype=torch.float32)
            edge_index = edges.T 

            nb_nodes = features.shape[0] 
            nb_classes = len(set(labels)) 

            num_classes = np.max(labels) + 1
            onehot_labels = np.eye(num_classes)[labels]

            adj = sp.csc_matrix((np.ones(len(edges)), (row, col)), shape=(nb_nodes, nb_nodes))

        elif self.name == "wiki":  

            
            data = np.load('dataset/wiki/raw/wiki.npz')

            adj_data = data['adj_data']
            adj_indices = data['adj_indices']
            adj_indptr = data['adj_indptr']
            adj_shape = data['adj_shape']
            adj = sp.csr_matrix((adj_data, adj_indices, adj_indptr), shape=adj_shape)


            row = adj_indices 
            col = np.repeat(np.arange(adj_shape[0]), np.diff(adj_indptr))
            edge_index = np.vstack((row, col))
            edge_weight = torch.tensor(adj_data, dtype=torch.float32)

            attr_data = data['attr_data']
            attr_indices = data['attr_indices']
            attr_indptr = data['attr_indptr']
            attr_shape = data['attr_shape']
            features = sp.csr_matrix((attr_data, attr_indices, attr_indptr), shape=attr_shape)


            labels = data['labels']
            nb_nodes = int(adj_shape[0])
            nb_classes = len(np.unique(labels))
            encoder = OneHotEncoder(sparse_output=False)
            onehot_labels = encoder.fit_transform(labels.reshape(-1, 1))
            
            row = torch.tensor(row, dtype=torch.long)
            col = torch.tensor(col, dtype=torch.long)
            edge_index = torch.tensor(edge_index, dtype=torch.long)
            labels = torch.tensor(labels, dtype=torch.long)
            onehot_labels = torch.tensor(onehot_labels, dtype=torch.float32)

        
        elif self.name in ("wisconcin","texas"):   
            #读取

            data = np.load(osp.join(self.raw_dir, 'adj.npz'))
            path_csv = osp.join(self.raw_dir, 'labels.csv')
            labels_data = np.loadtxt(path_csv, delimiter=",", dtype=int)
            path_features = osp.join(self.raw_dir, 'features.npz')
            data_features = np.load(path_features)
            #adj
            indices = data["indices"]
            indptr = data["indptr"]
            shape = data["shape"]
            edge_weight = data["data"]
            #fea
            indices_f = data_features["indices"]  
            indptr_f = data_features["indptr"]    
            shape_f = data_features["shape"]  
            data_f = data_features["data"]       
            
            features = sp.csc_matrix((data_f, indices_f, indptr_f), shape=shape_f)
            
            row = indices 
            col = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
            edge_index = np.vstack((row, col))
            
            adj = np.zeros(shape)
            adj[row, col] = edge_weight
            adj = sp.csc_matrix(adj)
            row = torch.tensor(row, dtype=torch.long)
            col = torch.tensor(col, dtype=torch.long)
            edge_weight = torch.tensor(edge_weight, dtype=torch.float32)
            edge_index = torch.tensor(edge_index, dtype=torch.long)
            
            #labels
            labels = torch.tensor(labels_data, dtype=torch.long)
            nb_classes = len(torch.unique(labels).tolist())
            onehot_labels = torch.nn.functional.one_hot(labels, num_classes=nb_classes).float()
            nb_nodes = int(shape[0])
        

        elif self.name in ("slashdot", "epinions"):
            data = []
            edge_weight = []
            edge_index = []
            node_map = {}
            file_path = f'dataset/{self.name}/raw/{self.name}.csv'
            with open(file_path, 'r') as f:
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
            nb_nodes = edge_num_node
            features = set_spectral_adjacency_reg_features(edge_num_node, edge_index, edge_weight, 2)
            labels = None
            nb_classes = 0
            onehot_labels = None
            adj = sp.csc_matrix(
                (edge_weight.numpy(), (edge_index[0].numpy(), edge_index[1].numpy())),
                shape=(nb_nodes, nb_nodes)
            )
        elif self.name == "mutag":
            edges = np.loadtxt("dataset/mutag/raw/MUTAG_A.txt", dtype=int, delimiter=",")
            graph_indicator = np.loadtxt("dataset/mutag/raw/MUTAG_graph_indicator.txt", dtype=int)
            graph_labels = np.loadtxt("dataset/mutag/raw/MUTAG_graph_labels.txt", dtype=int)
            node_labels = np.loadtxt("dataset/mutag/raw/MUTAG_node_labels.txt", dtype=int)
            edge_labels = np.loadtxt("dataset/mutag/raw/MUTAG_edge_labels.txt", dtype=int)

            row, col = edges[:, 0] - 1, edges[:, 1] - 1 
            row = torch.tensor(row, dtype=torch.long)
            col = torch.tensor(col, dtype=torch.long)
            edge_index = torch.stack([row, col])
            edge_weight = torch.ones(len(row))  
            nb_nodes = len(graph_indicator)
            labels = torch.tensor(graph_labels, dtype=torch.long)
            nb_classes = len(torch.unique(labels))
            modified_labels = torch.where(labels == -1, torch.tensor(0,dtype=torch.long), labels)
            features = torch.tensor(node_labels, dtype=torch.long).view(-1, 1) 
            edge_weight = torch.tensor(edge_labels) 
            onehot_labels = torch.nn.functional.one_hot(modified_labels, num_classes=nb_classes)
            adj = sp.csc_matrix((np.ones(len(row)), (row, col)), shape=(nb_nodes, nb_nodes))
            adj = torch.tensor(adj.toarray(), dtype=torch.long)
                
        #彭霄吟
        elif self.name == "washington":
            # 1. 构建稀疏矩阵（获得nb_nodes, adj）
            path_adj = self.raw_file_paths[0]
            file = np.load(path_adj)
            indices = file['indices']
            indptr = file['indptr']
            shape = file['shape']
            data = file['data']
            adj = sp.csc_matrix((data, indices, indptr), shape=shape)   # 由file['format']可知存储格式为csc
            nb_nodes = adj.shape[0]  # 节点数
            
            # 2.构建节点标签信息（获得nb_classes, labels, onehot_labels）
            path_labels = self.raw_file_paths[1]
            labels = torch.from_numpy(np.loadtxt(path_labels, delimiter=",")).to(torch.long)
            nb_classes = np.size(np.unique(labels))     
            onehot_labels = torch.nn.functional.one_hot(labels, num_classes=nb_classes)

            # 3. 提取边信息并转换为PyTorch张量（获得row, col, edge_weight, edge_index）
            row, col = adj.nonzero()  # 非零元素的行和列索引
            weights = adj.data  # 边的权重
            edge_index = torch.tensor([row, col], dtype=torch.long)  # 边索引 [2, num_edges]
            edge_weight = torch.tensor(weights, dtype=torch.float)  # 边的权重

            # 4. 获取节点特征（获得features）
            path_adj = self.raw_file_paths[2]
            file = np.load(path_adj)
            indices = file['indices']
            indptr = file['indptr']
            shape = file['shape']
            data = file['data']
            features = sp.csc_matrix((data, indices, indptr), shape=shape)
            
        elif self.name == "telegram":
            # 1. 构建稀疏矩阵（获得nb_nodes, adj）
            path_adj = self.raw_file_paths[0]
            file = np.load(path_adj)
            indices = file['indices']
            indptr = file['indptr']
            shape = file['shape']
            data = file['data']
            adj = sp.csc_matrix((data, indices, indptr), shape=shape)
            nb_nodes = adj.shape[0]  # 节点数
            
            # 2.构建节点标签信息（获得nb_classes, labels, onehot_labels）
            path_labels = self.raw_file_paths[1]
            labels = torch.from_numpy(np.load(path_labels)).to(torch.long)
            nb_classes = np.size(np.unique(labels))
            onehot_labels = torch.nn.functional.one_hot(labels, num_classes=nb_classes)

            # 2. 提取边信息并转换为PyTorch张量（获得row, col, edge_weight, edge_index）
            row, col = adj.nonzero()  # 非零元素的行和列索引
            weights = adj.data  # 边的权重
            edge_index = torch.tensor([row, col], dtype=torch.long)  # 边索引 [2, num_edges]
            edge_weight = torch.tensor(weights, dtype=torch.float)  # 边的权重

            # 3. 获取节点特征（获得features）
            features = np.random.rand(nb_nodes, 5)  # 没有指定，故随机生成
            
    
        elif self.name == "chameleonfilterdir":  #chameleon原始数据集有错误需要使用这个过滤后的，squirrel同理
            # 1. 提取数据（获得features, edge_index, labels）
            path = self.raw_file_paths[0]
            data = np.load(path)
            features = torch.tensor(data['node_features'], dtype=torch.float)  # 节点特征
            edge_index = torch.tensor(data['edges'], dtype=torch.long).t()  # 边的索引 (转置为 [2, num_edges])
            labels = torch.tensor(data['node_labels'])  # 节点标签
            
            # 2. 处理数据（获得nb_nodes, nb_classes, onehot_labels, row, col, adj, edge_weight）
            nb_nodes = features.size(0)
            nb_classes = np.size(np.unique(labels))
            onehot_labels = torch.nn.functional.one_hot(labels, num_classes=nb_classes)
            row = edge_index[0]  # 第一行是源节点
            col = edge_index[1]  # 第二行是目标节点
            adj = torch.zeros((nb_nodes, nb_nodes), dtype=torch.long)
            adj[row, col] = 1   # 构建邻接矩阵
            edge_weight = torch.ones(edge_index.size(1), dtype=torch.float32)   # 没有给出权重，默认为无权图

        elif self.name == "squirrelfilterdir":  
            # 1. 提取数据（获得features, edge_index, labels）
            path = self.raw_file_paths[0]
            data = np.load(path)
            features = torch.tensor(data['node_features'], dtype=torch.float)  # 节点特征
            edge_index = torch.tensor(data['edges'], dtype=torch.long).t()  # 边的索引 (转置为 [2, num_edges])
            labels = torch.tensor(data['node_labels'])  # 节点标签
            
            # 2. 处理数据（获得nb_nodes, nb_classes, onehot_labels, row, col, adj, edge_weight）
            nb_nodes = features.size(0)
            nb_classes = np.size(np.unique(labels))
            onehot_labels = torch.nn.functional.one_hot(labels, num_classes=nb_classes)
            row = edge_index[0]  # 第一行是源节点
            col = edge_index[1]  # 第二行是目标节点
            adj = torch.zeros((nb_nodes, nb_nodes), dtype=torch.long)
            adj[row, col] = 1   # 构建邻接矩阵
            edge_weight = torch.ones(edge_index.size(1), dtype=torch.float32)   # 没有给出权重，默认为无权图
            
        elif self.name == "actor":  
            # 1. 提取数据（获得features, edge_index, labels）
            path = self.raw_file_paths[0]
            data = np.load(path)                
            features = torch.tensor(data['node_features'], dtype=torch.float)  # 节点特征
            edge_index = torch.tensor(data['edges'], dtype=torch.long).t()  # 边的索引 (转置为 [2, num_edges])
            labels = torch.tensor(data['node_labels'])  # 节点标签

            # 2. 处理数据（获得nb_nodes, nb_classes, onehot_labels, row, col, adj, edge_weight）
            nb_nodes = features.size(0)
            nb_classes = np.size(np.unique(labels))
            onehot_labels = torch.nn.functional.one_hot(labels, num_classes=nb_classes)
            row = edge_index[0]  # 第一行是源节点
            col = edge_index[1]  # 第二行是目标节点
            adj = torch.zeros((nb_nodes, nb_nodes), dtype=torch.long)
            adj[row, col] = 1   # 构建邻接矩阵
            edge_weight = torch.ones(edge_index.size(1), dtype=torch.float32)   # 没有给出权重，默认为无权图
        
        elif self.name == "wikics":
            # 1. 提取数据（获得features, labels）
            path = self.raw_file_paths[0]
            with open(path, 'r') as file:
                data = json.load(file)
            features = torch.tensor(data['features'])
            labels = torch.tensor(data['labels'])
            adj_list = data['links']
            
            # 2. 将邻接表(adjacent lists)转换为邻接矩阵（获取adj）
            # 顶点数量
            n = len(adj_list)
            # 初始化 n x n 的零矩阵
            adj = np.zeros((n, n), dtype=int)
            # 填充邻接矩阵
            for i, neighbors in enumerate(adj_list):
                for neighbor in neighbors:
                    adj[i][neighbor] = 1
            
            # 3. 处理数据（获得nb_nodes, nb_classes, onehot_labels, row, col, edge_weight）
            nb_nodes = features.size(0)
            nb_classes = np.size(np.unique(labels))
            onehot_labels = torch.nn.functional.one_hot(labels, num_classes=nb_classes)
            row, col = adj.nonzero()  # 非零元素的行和列索引
            edge_index = torch.tensor([row, col], dtype=torch.long)  # 边索引 [2, num_edges]
            edge_weight = torch.ones(edge_index.size(1), dtype=torch.float32)   # 没有给出权重，默认为无权图
        
        elif self.name == "air":
            # 1. 提取数据（获得features, labels）
            path = osp.join(self.raw_dir, 'train_graph_kth_order_matrices.pickle')
            with open(path, 'rb') as file:
                data = pkl.load(file)
        # g = DirGraph(row, col, edge_weight, edge_index, nb_nodes, nb_classes, features, labels, onehot_labels, adj)
        
        
        

        elif self.name in ("cora",  "pubmed"):
            adj, features, onehot_labels, ori_idx_train, idx_val, idx_test = load_data(self.name, self.raw_dir)
            nb_nodes = features.shape[0]
            labels = labels = [np.where(r==1)[0][0] if r.sum() > 0 else -1 for r in onehot_labels]
            labels = torch.LongTensor(labels)
            nb_classes = max(labels).item() + 1
            row, col = np.nonzero(adj)
            edge_index = np.stack((row, col), axis=0)
            edge_weight = adj.data
            
        elif self.name == "citeseerdir":
            with np.load(self.raw_file_paths[0], allow_pickle=True) as loader:
                loader = dict(loader)
                adj = sp.csr_matrix((loader['adj_data'], loader['adj_indices'],
                                           loader['adj_indptr']), shape=loader['adj_shape'])
                row = adj.tocoo().row
                col = adj.tocoo().col
                features = sp.csr_matrix((loader['attr_data'], loader['attr_indices'],
                                          loader['attr_indptr']), shape=loader['attr_shape'])
                labels = loader.get('labels')
            edge_weight = adj.data
            edge_index = np.vstack((row, col))
                # adj = sp.csc_matrix((loader['adj_data'], loader['adj_indices'], loader['adj_indptr']), shape=loader['adj_shape'])
            # edge_index = edge_index.tocoo()
            # edge_index = coomatrix_to_torch_tensor(edge_index)
            edge_index = torch.LongTensor(edge_index)
            undi_edge_index = torch.unique(edge_index, dim=1)
            undi_edge_index = remove_self_loops(undi_edge_index)[0]
            row, col = undi_edge_index
            edge_weight = torch.ones(len(row))

            features = torch.from_numpy(features.todense()).float()
            nb_nodes = features.shape[0]
            labels = torch.from_numpy(labels).long()
            nb_classes = np.size(np.unique(labels))
            onehot_labels = torch.nn.functional.one_hot(labels, num_classes=nb_classes)


       

        g = DirGraph(row, col, edge_weight, edge_index, nb_nodes, nb_classes, features, labels, onehot_labels, adj)
# (self, row, col, edge_weight, edge_index, nb_nodes, nb_classes, features=None, labels=None, onehot_labels = None, adj=None)
        with open(self.processed_file_paths, 'wb') as rf:
           try:
               pkl.dump(g, rf)
           except IOError as e:    
               print(e)
               exit(1)

    def __getitem__(self, idx):
        
        features = self.features
        label = self.labels[idx]
        onehot_label = self.onehot_labels[idx]
        adj = self.adj
        edge_index = self.edge_index
        edge_weight = self.edge_weight

        return {
            'features': features,
            'labels': label,
            'onehot_labels': onehot_label,
            'edge_index': edge_index,
            'edge_weight': edge_weight,
            'adj': adj,
            'index' : idx
        }