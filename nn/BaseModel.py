import torch.nn as nn
import torch
import os
import pickle
from torch_geometric.data import InMemoryDataset, Data
import sys

sys.path.append("../")
from ..data.BaseDataset import BaseDataset


class BaseModel(nn.Module):
    def __init__(self, preprocess_base_flag = False,  *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.preprocess_base_flag = preprocess_base_flag
        self.get_preprocess_info()
        pass


    def get_preprocess_info(self):
        from .modelPreprocess import modelRelPreProcessSaveNameGener    
        
        if self.preprocess_base_flag:
            # 根据模型的特点手动定义与存储的预处理文件名字相关的参数
            self.preprocess_args_dict = {
                "model_name" : type(self).__name__
            }
            # model_name是不可变参数，其他与预处理相关的参数在重写时写在get_preprocess_info的定义中

            self.save_preprocess_fname= modelRelPreProcessSaveNameGener(self.preprocess_args_dict)        

    def load_processed_graph_attr(self, gdata, adict):
        for key, value in adict.items():
            setattr(gdata, key, value)
        return 

    def preprocess1graph(self, graph_data) :
        graph_attr_dict = {}
        return graph_attr_dict

    # def preprocess1graphImmutable(self, graph_data) :
    #     immutable_attr_dict = {}
    #     return immutable_attr_dict

    @staticmethod
    def get_graph_ref_dataset(dataset, i=0):
        if isinstance(dataset, list):
            graph = dataset[i]
        elif isinstance(dataset, Data):
            graph = dataset
        elif isinstance(dataset, InMemoryDataset) and len(dataset) == 1:
            graph = dataset.data
        elif isinstance(dataset, BaseDataset): # 自定义的BaseDataset
            graph = dataset.data[i]
        else:
            raise NotImplementedError("get_graph_ref_dataset, dataset type not supported")
        return graph

    def preprocess(self, dataset, preprocess_root, repreprocess = False):
        """inplace地修改dataset，为其中的每个图加上对应的预处理结果。
        preprocess_root指明了当前处理的数据所在的路径。对于在View上的数据，preprocess_root的最后几级目录是/数据集的名称/preprocess/view名称/，否则是/数据集的名称/preprocess/
        
        顶层模块要调用各个底层模块的preprocess过程。
        单一模块直接调用preprocess就可以。
        能独立写出来的preprocess过程一定要分开，顶层模块的 preprocess 只负责组装。

        Args:
            dataset (_type_): _description_
            preprocess_root (_type_): 保存模型相关预处理的根路径
        """
        # preprocess_root是某个数据集的preprocess文件夹，如果包含视图则加上对应视图名称，比如acyclicView
        preprocess_save_path = os.path.join(preprocess_root, self.save_preprocess_fname)
        preprocess_save_path = preprocess_save_path + ".pkl"
        os.makedirs(preprocess_root, exist_ok=True)
        preprocess_datalist_dict = {}
        
        # 如果已经存在对应的文件，直接加载
        if os.path.exists(preprocess_save_path) and (not repreprocess):
            with open(preprocess_save_path, 'rb') as f:
                preprocess_datalist_dict = pickle.load(f)   
        
        else:
            for i in range(len(dataset)):
                graph = self.get_graph_ref_dataset(dataset, i)
                preprocess_attr_dict = self.preprocess1graph(graph) # jznote 特定于模型, inplace给graph加上属性
                if i == 0:
                    # 首次处理，给存attr的dict加上对应的键，并初始化相应的列表
                    for key, value in preprocess_attr_dict.items():
                        preprocess_datalist_dict[key] = []
                        preprocess_datalist_dict[key].append(value)
                else:
                    for key, value in preprocess_attr_dict.items():
                        preprocess_datalist_dict[key].append(value)
        with open(preprocess_save_path, 'wb') as f:
            pickle.dump(preprocess_datalist_dict, f)             
        # end of process func
        for i in range(len(dataset)):
            graph = self.get_graph_ref_dataset(dataset, i)
            preprocess_attr_dict = {}
            for key, value in preprocess_datalist_dict.items():
                preprocess_attr_dict[key] = value[i]
            self.load_processed_graph_attr(graph, preprocess_attr_dict)
        return


    def forward(self, data):
        raise NotImplementedError
