from typing import Callable
import time
from torch_geometric.data import Data
import pickle
import os
import torch

import copy
import os.path as osp
import re
import sys
import warnings
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Callable, List, Optional, Tuple, Union

import numpy as np
import torch.utils.data
from torch import Tensor

from torch_geometric.data.data import BaseData
from torch_geometric.data.makedirs import makedirs

#from utils import file_exist

IndexType = Union[slice, Tensor, np.ndarray, Sequence]



# 用列表存储每个图，可以直接访问每个图的引用并修改其中的属性,暂时作为图级别任务数据集
class BaseDataset:
    """
    对于内部存储的list[PYG.Data]的封装
    对外提供直接用索引访问的接口,即dataset[i] = copy.copy(dataset.data[i]) 
    用浅拷贝的场景适用于多种不同模型堆叠起来后可能出现data.x = model1.forward(data.x)
    data.x = model2.forward(data.x), 这样算完以后data.x这个指针会被修改,因为模型
    前向传播的时候一般都要新创建一个tensor,让data.x指向新创建的tensor,用浅拷贝可以保证
    原始dataset中的data.x指针不会被修改,便于下一个epoch的训练。
    """
    def __init__(self, rootstr = None, data_list = None, **kwargs):
        self.root = rootstr
        self.data = None # [PYG.Data]
        self._indices: Optional[Sequence] = None      

        if data_list is not None:
            self.data = data_list 
        return



    def init_from_file(self, rootstr):
        """如果生成raw_graphs和processed_graphs的过程中需要额外参数,需要在子类中重写这个方法

        Args:
            rootstr (_type_): _description_

        Raises:
            FileNotFoundError: _description_
        """

        self.root = rootstr
        # 原始图不存在，则需要调用下载函数或者生成函数进行生成
        if not os.path.isfile(self.raw_paths[0]):
            self.generate_graphs_dataset()  
        # 如果处理好的图不存在，则进行处理
        if not os.path.isfile(self.processed_paths[0]):  
            self.process()

        if not os.path.isfile(self.processed_paths[0]): 
            raise FileNotFoundError(f"processed file {self.processed_paths[0]} not found after process()")
        with open(self.processed_paths[0], 'rb') as f:
            self.data = pickle.load(f)   
             
    def __len__(self):
        return len(self.indices())

    def get_data_inplace(self, idx):
        return (self.data[idx])
    
    def get_data_copy(self, idx):
        return (copy.copy(self.data[idx]))
    
    def get(self, idx: int):
        return self.get_data_copy(idx)

    def indices(self) -> Sequence:
        return range(self.len()) if self._indices is None else self._indices

    def __getitem__(
        self,
        idx: Union[int, np.integer, IndexType],
    ):
        r"""In case :obj:`idx` is of type integer, will return the data object
        at index :obj:`idx` (and transforms it in case :obj:`transform` is
        present).
        In case :obj:`idx` is a slicing object, *e.g.*, :obj:`[2:5]`, a list, a
        tuple, or a :obj:`torch.Tensor` or :obj:`np.ndarray` of type long or
        bool, will return a subset of the dataset at the specified indices."""
        if (isinstance(idx, (int, np.integer))
            # 索引单个图
                or (isinstance(idx, Tensor) and idx.dim() == 0)
                or (isinstance(idx, np.ndarray) and np.isscalar(idx))):

            data = self.get(self.indices()[idx])
            return data

        else:
            # 对数据集进行切片，得到子数据集
            return self.index_select(idx)

    def index_select(self, idx: IndexType):
        r"""Creates a subset of the dataset from specified indices :obj:`idx`.
        Indices :obj:`idx` can be a slicing object, *e.g.*, :obj:`[2:5]`, a
        list, a tuple, or a :obj:`torch.Tensor` or :obj:`np.ndarray` of type
        long or bool."""
        indices = self.indices()

        if isinstance(idx, slice):
            start, stop, step = idx.start, idx.stop, idx.step
            # Allow floating-point slicing, e.g., dataset[:0.9]
            if isinstance(start, float):
                start = round(start * len(self))
            if isinstance(stop, float):
                stop = round(stop * len(self))
            idx = slice(start, stop, step)

            indices = indices[idx]

        elif isinstance(idx, Tensor) and idx.dtype == torch.long:
            return self.index_select(idx.flatten().tolist())

        elif isinstance(idx, Tensor) and idx.dtype == torch.bool:
            idx = idx.flatten().nonzero(as_tuple=False)
            return self.index_select(idx.flatten().tolist())

        elif isinstance(idx, np.ndarray) and idx.dtype == np.int64:
            return self.index_select(idx.flatten().tolist())

        elif isinstance(idx, np.ndarray) and idx.dtype == bool:
            idx = idx.flatten().nonzero()[0]
            return self.index_select(idx.flatten().tolist())

        elif isinstance(idx, Sequence) and not isinstance(idx, str):
            indices = [indices[i] for i in idx]

        else:
            raise IndexError(
                f"Only slices (':'), list, tuples, torch.tensor and "
                f"np.ndarray of dtype long or bool are valid indices (got "
                f"'{type(idx).__name__}')")

        dataset = copy.copy(self)
        dataset._indices = indices
        return dataset

    def shuffle(
        self,
        return_perm: bool = False,
    ):
        r"""Randomly shuffles the examples in the dataset.

        Args:
            return_perm (bool, optional): If set to :obj:`True`, will also
                return the random permutation used to shuffle the dataset.
                (default: :obj:`False`)
        """
        perm = torch.randperm(len(self))
        dataset = self.index_select(perm)
        return (dataset, perm) if return_perm is True else dataset

    def len(self):
        # self.len()返回的是完整的数据集的大小，即self.data的长度，而重载的运算符len(self)返回的是切片self.indices()的长度
        return len(self.data)

    def indices(self) -> Sequence:
        return range(self.len()) if self._indices is None else self._indices    

    def process(self):
        return 
        processed_data_list  = []
        os.makedirs(os.path.dirname(self.processed_paths[0]), exist_ok=True)
        with open(self.processed_paths[0], 'wb') as f:        
            pickle.dump(processed_data_list, f)    
    
    def generate_graphs_dataset(self):
        return 
        data_list  = []
        os.makedirs(os.path.dirname(self.raw_paths[0]), exist_ok=True)
        with open(self.raw_paths[0], 'wb') as f:
            pickle.dump(data_list, f)        



    @property
    def raw_paths(self):
        return [os.path.join(self.root, "raw", raw_file) for raw_file in self.raw_file_names] # 默认[0]是生成的图，[1]是对图的切分

    @property
    def processed_paths(self):
        return [os.path.join(self.root, "processed", processed_file) for processed_file in self.processed_file_names] # 默认[0]是生成的图

    @property
    def raw_file_names(self):
        return ['raw_graphs.pkl']
    
    @property
    def processed_file_names(self):
        return ['processed_graphs.pkl']


