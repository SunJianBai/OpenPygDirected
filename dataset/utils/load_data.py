import os.path as osp
import numpy as np
import scipy.sparse as sp
import networkx as nx
import pandas as pd
import os
import torch
import shutil
import torch_geometric.transforms as T
from torch_geometric.data import Data
from .Citation import Citation
from torch_geometric.utils import to_undirected, is_undirected
from torch_geometric.data import InMemoryDataset

from data import DAG_data
from data.directeddata import DirectedDataset
from dataset.utils.ogb import OGB
from data.dasbmdataset import DASBMDataset
from data.maldataset import MalNetTinyDataset
from ogb.graphproppred import PygGraphPropPredDataset
from ogb.nodeproppred import PygNodePropPredDataset


def load_directed_graph(logger, args, name, root, k, node_split, node_split_id, edge_split, edge_split_id):#logger, 
    if name.lower() in ("cora_ml", "citeseerdir", "chameleonfilterdir",
                        "squirrelfilterdir", "wikics", "tolokers", 
                        "amazon_rating", "amazon-computers", "texas",
                        "cornell", "wisconsin", "slashdot", "epinions", 
                        "wikitalk", "roman-empire", "actor", "cora",
                        "citeseer", "pubmed", "twitch", "flickr", "reddit", 
                        "blog", "am_computer", "am_photo", "arxiv_year",
                        "chameleonfilterdir","cora_full",  "genius", 
                        "migration", "squirrelfilterdir", "wiki", "telegram",
                        "texas", "tolokers","washington", "air","ogbn-arxiv",
                        "pokec","ogbn_arxiv","snap_patents","mutag"):
        dataset = DirectedDataset(args, name, root, k, node_split, node_split_id, edge_split, edge_split_id) #这里是做了一个初步的数据集处理，有些数据集是带有官方划分的，有些是没有的
    elif name.lower() in ("arxivdir"):
        dataset = OGB(args, name, root, k, node_split, edge_split, edge_split_id)
    #elif name.lower() in ("arxivdir"):
    #    dataset = OGB(args, name, root, k, node_split, edge_split, edge_split_id)
    elif name.lower()  == "dasbm_graphcls":
        num_nodes_per_block_mean = args["num_nodes_per_block_mean"]
        prob_in_mean = args["prob_in_mean"]
        prob_next_mean = args["prob_next_mean"]
        prob_out_mean = args["prob_out_mean"]        
        dataset = DASBMDataset(
        num_nodes_per_block_mean,
        prob_in_mean,
        prob_next_mean,
        prob_out_mean,
        root=root
        )
    elif name.lower() == "malnettiny":
            # dataset = MalNetTiny(root=dataset_path)
        dataset = MalNetTinyDataset(root)
    elif name.lower() == "ogbg-code2":
        dataset = PygGraphPropPredDataset(name = 'ogbg-code2', root = root)

    elif name.lower() in ('ogbn-products', 'ogbn-proteins', 'ogbn-arxiv', 'ogbn-papers100M', 'ogbn-mag'):
        dataset = PygNodePropPredDataset(name = name, root = root)
        
    elif name.lower() in ('na_6', 'na_12', 'bn'):
        dataset =  DAG_data( name = name, root = root )   
        
    elif name.lower() == 'arxiv-year':
        dataset = PygNodePropPredDataset(name = 'ogbn_arxiv', root = root)
        # evaluator = Evaluator(name="ogbn-arxiv")
        # y = even_quantile_labels(dataset._data.node_year.flatten().numpy(), nclasses=5, verbose=False)
        # dataset._data.y = torch.as_tensor(y).reshape(-1, 1)
        # Tran, val and test masks are required during preprocessing. Setting them here to dummy values as
        # they are overwritten later for this dataset (see get_dataset_split function below)
        dataset._data.train_mask, dataset._data.val_mask, dataset._data.test_mask = 0, 0, 0

    else:
        raise ValueError(f"Unsupported dataset name: {name}")

    # if args.heterophily and name.lower() not in ("wikitalk", "slashdot", "epinions"):
    #     logger.info("Edge homophily: {}, Node homophily: {}, Linkx homophily: {}".format(round(dataset.edge_homophily, 4),
    #                                                                                    round(dataset.node_homophily, 4),
    #                                                                                    round(dataset.linkx_homophily, 4)))

    return dataset

def get_citation_dataset(name, alpha=0.1, recache=False, normalize_features=False, adj_type=None, transform=None):
    path = osp.join(osp.dirname(osp.realpath(__file__)))
    path = path.replace("/utils", "")
    file_path = osp.join(path, name, 'processed')
    if recache == True:
        print("Delete old processed data cache...")
        if osp.exists(file_path):
            shutil.rmtree(file_path)
        os.mkdir(file_path)
        print('Finish cleaning.')
    dataset = Citation(path, name, alpha, adj_type=adj_type)
    print('Finish dataset preprocessing.')
    if transform is not None and normalize_features:
        dataset.transform = T.Compose([T.NormalizeFeatures(), transform])
    elif normalize_features:
        dataset.transform = T.NormalizeFeatures()
    elif transform is not None:
        dataset.transform = transform
    return dataset