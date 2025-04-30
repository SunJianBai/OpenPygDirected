import math
import os
from random import random
import sys
import shutil
import numpy as np
import torch
from tqdm import tqdm
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from BaseDataset import BaseDataset  # 为了不报错的实验
from dagutils import covntx2pyg, decode_BN_to_igraph, decode_BN_to_tensor, decode_ENAS_to_igraph, decode_ENAS_to_tensor
import os.path as osp
import pickle as pkl
from base_data import DagGraph
# from .utils import pkl_read_file
from data.utils import download_to, file_exist  # 记得加点，要不然会默认调用OPENPYGDIRECTED中文件夹utils的__init__.py
from torch_geometric.data import Data, InMemoryDataset
from typing import Optional, Callable
import torch_geometric.data.data as tg_data


class DAG_data(InMemoryDataset):
    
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
    
    def __init__(self, name: str,root: str, transform: Optional[Callable] = None, pre_transform: Optional[Callable] = None):
        self.name = name
        self.root = osp.join(root, name)
        self.dataset_name = {
            'NA_6': 'final_structures6.txt',
            'NA_12': 'final_structures12.txt',
            'BN': 'asia_200k.txt',
        } 
        self.url = ('https://github.com/muhanzhang/D-VAE/blob/master/data/'+self.dataset_name[self.name]+'.txt')
        super().__init__(self.root, transform, pre_transform)
        # 添加 DataEdgeAttr 到允许列表
        torch.serialization.add_safe_globals([tg_data.DataEdgeAttr])
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)
        # self.g_num = self.data.y.shape[0]
        # # index = np.arange(self.g_num)
        # # self.train_idx =  index[:int(self.g_num * 0.9)]  
        # # self.test_idx = index[int(self.g_num * 0.9) :]
        # self.num_class = 1  
        # self.START_TYPE = 0 
        # self.END_TYPE = 1
        # if self.name == 'NA_6':
        #     self.num_vertex_type =6
        #     self.max_n = 8
        # elif self.name == 'NA_12':
        #     self.num_vertex_type = 12
        #     self.max_n = 14
        # elif self.name == 'BN':
        #     self.num_vertex_type = 8
        #     self.max_n = 10

    @property
    def raw_file_paths(self):
        filename = self.dataset_name[self.name]
        return [osp.join(self.raw_dir, filename)]
    
    @property
    def raw_file_names(self):
        return [self.dataset_name[self.name]]
    # @property
    # def processed_file_paths(self):
    #     return osp.join(self.processed_dir, f"{self.name}.pt")
    
    @property
    def processed_file_names(self):
        return [self.name+'.pt']
    
    def shuffle(self):
        random.shuffle(self.data)

    def process(self):
        num_vertex_type=1 
        max_n=0
        num_class=1
        if(self.name == 'NA_6'):#train\test 9\1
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
                g_list.append((g, y, n)) 
            data_list = covntx2pyg(g_list)
            # data_list.num_class = 1
            # data_list.num_vertex_type = n_types + 2  # original types + start/end types
            # data_list.max_n = max_n  # maximum number of nodes
            # data_list.START_TYPE = 0  # predefined start vertex type
            # data_list.END_TYPE = 1 # predefined end vertex type

        elif(self.name == 'NA_12'):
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
                g_list.append((g, y, n))  
            data_list = covntx2pyg(g_list)
            # data_list.num_class = 1
            # data_list.num_vertex_type = n_types + 2  # original types + start/end types
            # data_list.max_n = max_n  # maximum number of nodes
            # data_list.START_TYPE = 0  # predefined start vertex type
            # data_list.END_TYPE = 1 # predefined end vertex type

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
                    g_list.append((g, y, n)) 
            data_list = covntx2pyg(g_list)
            # data_list.num_class = 1  # how many classes of graphs
            # data_list.num_vertex_type = n_types + 2  # how many vertex types
            # data_list.max_n = max_n  # maximum number of nodes
            # data_list.START_TYPE = 0  # predefined start vertex type
            # data_list.END_TYPE = 1 # predefined end vertex type
 
            
        if self.pre_transform is not None:
            data_list = [self.pre_transform(data) for data in data_list]

        data, slices = self.collate(data_list)

        print('Saving...')
        torch.save((data, slices), self.processed_paths[0])

    
    def download(self):
        file_path = self.raw_file_paths[0]
        if osp.exists(file_path):
            print(f"File {file_path} already exists. Skipping download.")
            return
        print(f"Downloading {self.name} dataset from {self.url} to {file_path}")
        download_to(self.url, file_path)
    
    
    # def read_file(self):
    #     self.data = pkl_read_file(self.processed_file_paths)
    #     self.data_list=self.data.g_list
    #     self.g_num = self.data.g_num
    #     self.n_class = self.data.n_class
    #     self.g_class = self.data.g_class
    #     self.start = self.data.start
    #     self.end = self.data.end
    #     del self.data

    # def preprocess(self):
    #     if not file_exist(self.raw_file_paths):
    #         print("Downloading...")
    #         if not file_exist(self.raw_dir):
    #             os.makedirs(self.raw_dir)
    #         self.download()
    #         print("Downloading done!")

    #     if not file_exist(self.processed_file_paths):
    #         print("start Processing...")
    #         if not file_exist(self.processed_dir):
    #             os.makedirs(self.processed_dir)
    #         self.process()
    #         print("Processing done!")
            
            
            
if __name__ == "__main__":
    args = []
    dataset_path = osp.join(osp.dirname(osp.realpath(__file__)),'..', 'dataset')
    dataset = DAG_data('NA_6', dataset_path)
    print(dataset)
