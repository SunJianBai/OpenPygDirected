import math
import os
import shutil
import numpy as np
import torch
from tqdm import tqdm
from BaseDataset import BaseDataset
from dagutils import covntx2pyg, decode_BN_to_igraph, decode_BN_to_tensor, decode_ENAS_to_igraph, decode_ENAS_to_tensor, extract_zip, load_BN_graphs, load_ENAS_graphs
import os.path as osp
import pickle as pkl
from base_data import DagGraph
from utils import pkl_read_file
from utils import download_to, file_exist
from torch_geometric.data import Data
from ogb.graphproppred import PygGraphPropPredDataset
import pandas as pd
from ogb.io.read_graph_pyg import read_graph_pyg
class DagDataset(BaseDataset):
    
    def __init__(self, args, name, root, k=0, edge_split_id=0):
        self.name = name
        self.root = osp.join(root, self.name)
        self.raw_dir = osp.join(self.root, "raw")  
        self.processed_dir = osp.join(self.root, "processed") 
        self.preprocess()
        self.read_file()
        super().__init__(self.root,self.data_list)
        # if self.name in ("NA1","NA2", "BN"):
        index = np.arange(self.g_num)
        self.train_idx =  index[:int(self.g_num * 0.9)]  
        self.test_idx = index[int(self.g_num * 0.9) :]  
        # elif self.name == "obgb_code2":
        #     master = pd.read_csv(os.path.join(self.raw_dir, 'master.csv'), index_col = 0)
        #     name = '-'.join(self.name.split('_'))
        #     meta_info = master[name]
        #     if split_type is None:
        #         split_type = meta_info['split']
        #     dir = osp.join(self.processed_dir, "code2", "raw")
        #     path = osp.join(dir, 'split', split_type)
        #     # short-cut if split_dict.pt exists
        #     if os.path.isfile(os.path.join(path, 'split_dict.pt')):
        #         return torch.load(os.path.join(path, 'split_dict.pt'))
        #     train_idx = pd.read_csv(osp.join(path, 'train.csv.gz'), compression='gzip', header = None).values.T[0]
        #     self.train_idx = torch.tensor(train_idx, dtype = torch.long)
        #     valid_idx = pd.read_csv(osp.join(path, 'valid.csv.gz'), compression='gzip', header = None).values.T[0]
        #     self.valid_idx = torch.tensor(valid_idx, dtype = torch.long)
        #     test_idx = pd.read_csv(osp.join(path, 'test.csv.gz'), compression='gzip', header = None).values.T[0]
        #     self.test_idx = torch.tensor(test_idx, dtype = torch.long)


    @property
    def raw_file_paths(self):
        
        dataset_name = {
            'NA1': 'final_structures6.txt',
            'NA2': 'final_structures12.txt',
            'BN': 'asia_200k.txt',
            'ogbg_code2':'code2.zip'
        } 
        filename = dataset_name[self.name]
        return [osp.join(self.raw_dir, filename)]
    
    @property
    def processed_file_paths(self):
        return osp.join(self.processed_dir, f"{self.name}.daggraph")
     
    def process(self):
        num_vertex_type=1 
        max_n=0
        num_class=1
        if(self.name == 'NA1'):#train\test 9\1
            g_list = []
            max_n = 0
            with_y=True
            burn_in=1000
            n_types=6
            fmt='igraph'
            with open(self.raw_file_paths[0], 'r') as f:
             for i, row in enumerate(tqdm(f)):
                if i < burn_in:#去除前1000次波动
                    continue
                if row is None:
                    break
                if with_y:
                    row, y = eval(row)
                else:
                    row = eval(row)
                    y = 0.0
                if fmt == 'igraph':
                    g, n = decode_ENAS_to_igraph(row)
                elif fmt == 'string':
                    g, n = decode_ENAS_to_tensor(row, n_types)
                max_n = max(max_n, n)
                g_list.append((g, y)) 
            g_list = covntx2pyg(g_list)
            num_class = 1
            num_vertex_type = n_types + 2  # original types + start/end types
            max_n = max_n  # maximum number of nodes
            START_TYPE = 0  # predefined start vertex type
            END_TYPE = 1 # predefined end vertex type
            ng = len(g_list)
        elif(self.name == 'NA2'):
            g_list = []
            max_n = 0
            with_y=True
            burn_in=1000
            n_types=12
            fmt='igraph'
            with open(self.raw_file_paths[0], 'r') as f:
             for i, row in enumerate(tqdm(f)):
                if i < burn_in:#去除前1000次波动
                    continue
                if row is None:
                    break
                if with_y:
                    row, y = eval(row)
                else:
                    row = eval(row)
                    y = 0.0
                if fmt == 'igraph':
                    g, n = decode_ENAS_to_igraph(row)
                elif fmt == 'string':
                    g, n = decode_ENAS_to_tensor(row, n_types)
                max_n = max(max_n, n)
                g_list.append((g, y))  
            g_list = covntx2pyg(g_list)
            num_class = 1
            num_vertex_type = n_types + 2  # original types + start/end types
            max_n = max_n  # maximum number of nodes
            START_TYPE = 0  # predefined start vertex type
            END_TYPE = 1 # predefined end vertex type
            ng = len(g_list)
        elif(self.name == 'BN'):
            g_list = []
            max_n = 0
            with_y=True
            burn_in=1000
            n_types=8
            fmt='igraph'
            with open(self.raw_file_paths[0], 'r') as f:
                for i, row in enumerate(tqdm(f)):
                    if row is None:
                        break
                    if with_y:
                        row, y = eval(row)
                    else:
                        row = eval(row)
                        y = 0.0
                    if fmt == 'igraph':
                        g, n = decode_BN_to_igraph(row)
                    elif fmt == 'string':
                        g, n = decode_BN_to_tensor(row, n_types)
                    max_n = max(max_n, n)
                    assert(max_n == n)  # all BNs should have the same node number
                    g_list.append((g, y)) 
            g_list = covntx2pyg(g_list)
            num_class = 1  # how many classes of graphs
            num_vertex_type = n_types + 2  # how many vertex types
            max_n = max_n  # maximum number of nodes
            START_TYPE = 0  # predefined start vertex type
            END_TYPE = 1 # predefined end vertex type
            ng = len(g_list)     
        # elif(self.name == 'ogbg_code2'):
        #     # dataset = PygGraphPropPredDataset(name = 'ogbg-code2', root = self.root)
        #     master = pd.read_csv(os.path.join(self.raw_dir, 'master.csv'), index_col = 0)
        #     name = '-'.join(self.name.split('_'))
        #     meta_info = master[name]
        #     num_tasks = int(meta_info['num tasks'])
        #     eval_metric = meta_info['eval metric']
        #     task_type = meta_info['task type']
        #     __num_classes__ = int(meta_info['num classes'])
        #     num_class = __num_classes__
        #     binary = meta_info['binary'] == 'True'
        #     extract_zip(self.raw_file_paths[0], self.processed_dir)
        #     # shutil.move(self.processed_dir,self.root)
        #     # shutil.rmtree(self.root)  shutil.move(osp.join(self.original_root, self.download_name), self.root)
        #     add_inverse_edge = meta_info['add_inverse_edge'] == 'True'
        #     if meta_info['additional node files'] == 'None':
        #         additional_node_files = []
        #     else:
        #         additional_node_files = meta_info['additional node files'].split(',')

        #     if math.isnan(meta_info['additional edge files']):   
        #         additional_edge_files = []
        #     else:
        #         additional_edge_files = meta_info['additional edge files'].split(',')
        #     dir = osp.join(self.processed_dir, "code2", "raw")
        #     g_list = read_graph_pyg(dir, add_inverse_edge = add_inverse_edge, additional_node_files = additional_node_files, additional_edge_files = additional_edge_files, binary=binary)
        #     if task_type == 'subtoken prediction':
        #         graph_label_notparsed = pd.read_csv(osp.join(dir , 'graph-label.csv.gz'), compression='gzip', header = None).values
        #         graph_label = [str(graph_label_notparsed[i][0]).split(' ') for i in range(len(graph_label_notparsed))]

        #         for i, g in enumerate(g_list):
        #             g.y = graph_label[i]

        #     else:
        #         if binary:
        #             graph_label = np.load(osp.join(dir , 'graph-label.npz'))['graph_label']
        #         else:
        #             graph_label = pd.read_csv(osp.join(dir , 'graph-label.csv.gz'), compression='gzip', header = None).values

        #         has_nan = np.isnan(graph_label).any()

        #         for i, g in enumerate(g_list):
        #             if 'classification' in task_type:
        #                 if has_nan:
        #                     g.y = torch.from_numpy(graph_label[i]).view(1,-1).to(torch.float32)
        #                 else:
        #                     g.y = torch.from_numpy(graph_label[i]).view(1,-1).to(torch.long)
        #             else:
        #                 g.y = torch.from_numpy(graph_label[i]).view(1,-1).to(torch.float32)

        #     # if pre_transform is not None:
        #     #     data_list = [pre_transform(data) for data in data_list]

        #     # data, slices = collate(data_list)

        #     # print('Saving...')
        #     # torch.save((data, slices), self.processed_paths[0])
        #     ng = len(g_list)    
            
            
        #     ...
        # elif(self.name == 'self-citation'):
            
            ...
            
        g = DagGraph(g_list, ng, num_vertex_type,  max_n, num_class)

        with open(self.processed_file_paths, 'wb') as rf:
           try:
               pkl.dump(g, rf)
           except IOError as e:    
               print(e)
#                exit(1)

    
    def download(self):
        dataset_drive_url = {
            'BN': 'https://github.com/muhanzhang/D-VAE/blob/master/data/asia_200k.txt',
            'NA1': 'https://github.com/muhanzhang/D-VAE/blob/master/data/final_structures6.txt',
            'NA2': 'https://github.com/muhanzhang/D-VAE/blob/master/data/final_structures12.txt',
            "ogbg_code2": 'http://snap.stanford.edu/ogb/data/graphproppred/code2.zip'
        }
        file_url = dataset_drive_url[self.name]
        file_path = self.raw_file_paths[0]
        if osp.exists(file_path):
            print(f"File {file_path} already exists. Skipping download.")
            return

        print(f"Downloading {self.name} dataset from {file_url} to {file_path}")
        download_to(file_url, file_path)
        pass
    
    
    def read_file(self):
        self.data = pkl_read_file(self.processed_file_paths)
        self.data_list=self.data.g_list
        self.g_num = self.data.g_num
        self.n_class = self.data.n_class
        self.g_class = self.data.g_class
        self.start = self.data.start
        self.end = self.data.end
        del self.data

    def preprocess(self):
        if not file_exist(self.raw_file_paths):
            print("Downloading...")
            if not file_exist(self.raw_dir):
                os.makedirs(self.raw_dir)
            self.download()
            print("Downloading done!")

        if not file_exist(self.processed_file_paths):
            print("start Processing...")
            if not file_exist(self.processed_dir):
                os.makedirs(self.processed_dir)
            self.process()
            print("Processing done!")
            
            
            
if __name__ == "__main__":
    args = []
    dataset_path = osp.join(osp.dirname(osp.realpath(__file__)),'..', 'dataset')
    dataset = DagDataset(args, 'ogbg_code2', dataset_path)
    