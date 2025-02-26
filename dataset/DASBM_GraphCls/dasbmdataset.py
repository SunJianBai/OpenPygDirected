# 下游任务：全监督：图分类
from typing import Callable
import time
from torch_geometric.data import InMemoryDataset, Data
from torch_geometric.utils.convert import from_networkx
import pickle

import os

import random
import torch
from torch_geometric.data import Data
from torch_geometric.utils import degree
import sys

from ...data.BaseDataset import BaseDataset
from .data_util import DASBMGen

class DASBMDataset(BaseDataset):
    """图分类任务，预测图的聚簇内部和聚簇之间的反向连结/环，编号大的block中的节点对应的深度也大(在无环视图中),但节点深度与block编号不等同，1个聚簇block中可能有多次深度递增。
    

    Args:
        InMemoryDataset (_type_): _description_
    """
    def __init__(self, num_nodes_per_block_mean , prob_in_mean , prob_next_mean , prob_out_mean, root = None, data_list = None, transform = None, pre_transform = None, pre_filter= None, log = True, *args, **kwargs):
        self.root = root
        self.num_graphs_per_class = 100
        super().__init__(root)        
        self.init_from_file(root, num_nodes_per_block_mean , prob_in_mean , prob_next_mean , prob_out_mean)
        self.train_idx, self.valid_idx, self.test_idx = self.get_idx_split()        

    def init_from_file(self, rootstr, num_nodes_per_block_mean , prob_in_mean , prob_next_mean , prob_out_mean,):
        """如果生成raw_graphs和processed_graphs的过程中需要额外参数，需要在子类中重写这个方法

        Args:
            rootstr (_type_): _description_

        Raises:
            FileNotFoundError: _description_
        """

        self.root = rootstr
        # 原始图不存在，则需要调用下载函数或者生成函数进行生成
        if not os.path.isfile(self.raw_paths[0]):
            self.generate_graphs_dataset(num_nodes_per_block_mean , prob_in_mean , prob_next_mean , prob_out_mean)     # jztodo 根据参数配置文件传入对应的mean_probs等 
        
        # 如果处理好的图不存在，则进行处理
        if not os.path.isfile(self.processed_paths[0]):  
            self.process()

        if not os.path.isfile(self.processed_paths[0]): 
            raise FileNotFoundError(f"processed file {self.processed_paths[0]} not found after process()")
        with open(self.processed_paths[0], 'rb') as f:
            self.data = pickle.load(f)

    @property
    def raw_paths(self):
        return [os.path.join(self.root, "raw", raw_file) for raw_file in self.raw_file_names] # [0]是生成的DASBM图，[1]是对图的切分

    @property
    def raw_file_names(self):
        return ['graphs.pkl', 'split.pkl']
    
    @property
    def processed_file_names(self):
        return ['graphs.pt']

        """分别按照均值采样生成下述5种类型的图数据，组成图分类数据集
        线型图-0，大环图-1,分支图-2,星型图-3, 跳跃型线型图-4
        这几种类型的图的聚簇间邻接矩阵会逐个指定
        固定：num_blocks = 5
        需要进行均值采样的参数：
        num_nodes_per_block, prob_in > prob_next >> prob_out
        prob_out只在跳跃型线型图-4中非0


        """

    def generate_graphs_dataset(self, num_nodes_per_block_mean = 60, prob_in_mean = 0.15, prob_next_mean = 0.10, prob_out_mean = 0.05):
        num_graphs_per_class = self.num_graphs_per_class
        dataset_nx_graph_list = []
        for graph_label in range(5):
            cur_graph_list = []
            for _ in range(num_graphs_per_class):
                sizes, probs = self.gener_DASBM_args(graph_label,num_nodes_per_block_mean , prob_in_mean , prob_next_mean , prob_out_mean)
                nxG = self.generate_graph(sizes, probs)
                nxG.y = torch.tensor([graph_label], dtype=torch.long)
                cur_graph_list.append(nxG)
            dataset_nx_graph_list.append(cur_graph_list)
        # 创建对应的路径
        os.makedirs(os.path.dirname(self.raw_paths[0]), exist_ok=True)
        with open(self.raw_paths[0], 'wb') as f:
            pickle.dump(dataset_nx_graph_list, f)
        return


        


    def gener_DASBM_args(self, graph_label, num_nodes_per_block_mean = 60, prob_in_mean = 0.15, prob_next_mean = 0.10, prob_out_mean = 0.05):
        """根据采样对应的图属性，用于图的生成
        prob_in > prob_next >> prob_out
        根据图类别的不同，prob_next作用的位置不同

        Args:
            sizes (list[int]): 每个聚簇中的节点数的均值
            probs (list[list[float]]): 聚簇之间连结的概率的均值(类似于邻接矩阵的形式)
        """
        num_blocks = 5
        sizes = [random.randint(int(num_nodes_per_block_mean*0.8), int(num_nodes_per_block_mean*1.5)) for _ in range(num_blocks)]
        # probs = [[0 for _ in range(num_blocks)] for _ in range(num_blocks)]
        prob_in = random.uniform(prob_in_mean*0.8, prob_in_mean*1.5)
        prob_next = random.uniform(prob_next_mean*0.7, prob_next_mean*0.9)
        if graph_label == 0:
            # 线型图
            probs = [
                        [prob_in, prob_next, 0, 0, 0], 
                        [0, prob_in,  prob_next, 0, 0], 
                        [0, 0, prob_in,  prob_next, 0], 
                        [0, 0, 0, prob_in,  prob_next], 
                        [0, 0, 0, 0, prob_in]
                    ]
        elif graph_label == 1:
            # 大环图
            probs = [
                        [prob_in, prob_next, 0, 0, 0], 
                        [0, prob_in,  prob_next, 0, 0], 
                        [0, 0, prob_in,  prob_next, 0], 
                        [0, 0, 0, prob_in,  prob_next], 
                        [0, prob_next, 0, 0, prob_in]
                    ]
        elif graph_label == 2:
            # 分支图
            probs = [
                        [prob_in, prob_next, 0, prob_next, 0], 
                        [0, prob_in,  prob_next, 0, 0], 
                        [0, 0, prob_in,  0, 0], 
                        [0, 0, 0, prob_in,  prob_next], 
                        [0, 0, 0, 0, prob_in]
                    ]
        elif graph_label == 3:
            # 星型图
            probs = [
                        [prob_in, prob_next, prob_next, prob_next, prob_next], 
                        [0, prob_in,  0, 0, 0], 
                        [0, 0, prob_in,  0, 0], 
                        [0, 0, 0, prob_in,  0], 
                        [0, 0, 0, 0, prob_in]
                    ]
        elif graph_label == 4:
            # 聚合分支图
            probs = [
                        [prob_in, prob_next, prob_next, 0, 0], 
                        [0, prob_in,  0, prob_next, 0], 
                        [0, 0, prob_in,  prob_next, 0], 
                        [0, 0, 0, prob_in,  prob_next], 
                        [0, 0, 0, 0, prob_in]
                    ]

        return sizes, probs



    def generate_graph(self, sizes, probs,  acyclic_in = False, acyclic_out = False, seed = None):
        """生成DASBM图

        Args:
            sizes (list[int]): 每个聚簇中的节点数
            probs (list[list[float]]): 聚簇之间连结的概率(类似于邻接矩阵的形式),需要上三角形式，如果不是上三角形式，下三角的部分会被掩码变成0
        """
        # seed = int(time.time())
        # sizes = [1000, 2000, 3000]
        # probs = [[0.4, 0.05, 0.09], [0, 0.45, 0.1], [0, 0, 0.5]]
        nxg = DASBMGen.stochastic_acyclic_block_model(sizes=sizes, p = probs, seed=seed, acyclic_in = False,  acyclic_out = False, noSkip_connect_flag = True)
        # 先创建对应路径,exists_ok=True表示如果路径存在，不会报错
        # os.makedirs(os.path.dirname(self.raw_paths[0]), exist_ok=True)
        # with open(self.raw_paths[0], 'wb') as f:
        #     pickle.dump(nxg, f)
      
        return nxg

    def get_idx_split(self, train_ratio = 0.5, valid_ratio = 0.2, test_ratio = 0.3):
        # 每个聚簇中都按比例划分即可。比例基数设置为10
        # jztodo 存在划分则直接加载
        if os.path.isfile(self.raw_paths[1]):
            with open(self.raw_paths[1], 'rb') as f:
                split_dict = pickle.load(f)
            return  split_dict["train"], split_dict["valid"], split_dict["test"]
        
        # nxg_graphs_list是二维列表，每一行代表一种类型的图，在process中就是通过逐行拼接得到完整的pyg_graphs_list的
        # 根据num_graphs_per_class得到每个类别的划分区间
        # 要求每种类别的图在train, test, valid中的概率分布一致，即每个类别的图的划分比例相同
        num_graphs_per_class = self.num_graphs_per_class
        # 5种类型的图对应的区间分别如下：
        # [0, num_graphs_per_class)
        # [1*num_graphs_per_class, 2*num_graphs_per_class)
        # [2*num_graphs_per_class, 3*num_graphs_per_class)
        # [3*num_graphs_per_class, 4*num_graphs_per_class)
        # [4*num_graphs_per_class, 5*num_graphs_per_class)
        # 先构建划分区间的二维列表，保证每一行代表对应类别的图的编号
        graph_partition = []
        for graph_label in range(5):
            start = graph_label * num_graphs_per_class
            end = (graph_label + 1) * num_graphs_per_class
            type_idx = list(range(start, end))
            random.shuffle(type_idx)
            graph_partition.append(type_idx)

        train_idx = []
        valid_idx = []
        test_idx = []
        for graph_label in range(5):
            start = graph_label * num_graphs_per_class
            end = (graph_label + 1) * num_graphs_per_class
            # 从graph_partition中按比例取出train_idx, valid_idx, test_idx
            train_idx.extend(graph_partition[graph_label][:int(train_ratio * num_graphs_per_class)])
            valid_idx.extend(graph_partition[graph_label][int(train_ratio * num_graphs_per_class):int((train_ratio + valid_ratio) * num_graphs_per_class)])
            test_idx.extend(graph_partition[graph_label][int((train_ratio + valid_ratio) * num_graphs_per_class):])


            # train_idx.extend(list(range(start, start + int(train_ratio * num_graphs_per_class))))
            # valid_idx.extend(list(range(start + int(train_ratio * num_graphs_per_class), start + int((train_ratio + valid_ratio) * num_graphs_per_class))))

        # train_ratio, valid_ratio, test_ratio = train_ratio, valid_ratio, test_ratio
        # partitions = self.data.partition
        # jztodo
        split_dict = {
            "train": train_idx,
            "valid": valid_idx,
            "test": test_idx
        }
        with open(self.raw_paths[1], 'wb') as f:
            pickle.dump(split_dict, f)
        return train_idx, valid_idx, test_idx

    def process(self):
        with open(self.raw_paths[0], 'rb') as f:
            nxg_graphs_list = pickle.load(f)     
        pyg_graphs_list = []
        for list1 in nxg_graphs_list:
            for nxg in list1:
                # 构建pyg对象,只能保持结构特征，即edge_index和data.x, data.edge_attr，其他属性似乎不能保留？
                pyggraph = from_networkx(nxg)
                pyggraph.y = nxg.y
                # print("生成节点特征前",pyggraph)
                self.node_feature_gen(pyggraph)
                # print("生成节点特征后",pyggraph)
                # print(max(pyggraph.block))
                # 生成节点特征-出度、入度
                pyg_graphs_list.append(pyggraph)
        os.makedirs(os.path.dirname(self.processed_paths[0]), exist_ok=True)
        with open(self.processed_paths[0], 'wb') as f:
            pickle.dump(pyg_graphs_list, f)    
        return
        # torch.save((data, slices), self.processed_paths[0])

    def node_feature_gen(self, pygdata):
        edge_index = pygdata.edge_index
        n = pygdata.num_nodes
        # 计算每个节点的出度和入度
        out_degree = degree(edge_index[0],n , dtype=torch.float)
        in_degree = degree(edge_index[1],n , dtype=torch.float)

        # 将出度和入度作为新的特征添加到x中
        # 这里我们假设x已经是存在的节点特征矩阵
        x = torch.cat([out_degree.view(-1, 1), in_degree.view(-1, 1)], dim=1)

        # 更新Data对象
        pygdata.x = x
