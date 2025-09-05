from typing import Union, List, Optional

from torch_geometric.typing import OptTensor
from torch_geometric.utils import to_scipy_sparse_matrix, is_undirected
from torch_geometric.data import Data
import scipy.sparse as sp
import numpy as np
from torch import FloatTensor, LongTensor
from sklearn.preprocessing import StandardScaler

class DAG:
    r"""A data object describing a  directed graph.

    Args:
        x (Tensor, optional): 节点特征矩阵，可选参数，用于存储节点特征信息。
            形状为[num_nodes, num_node_features]，默认值为None。
        edge_index (LongTensor, optional): 图的连接关系，以COO格式存储，
            形状为[2, num_edges]，默认值为None。
        edge_weight (Tensor, optional): 边的权重值，形状为[num_edges,]，
            默认值为None。
        y (Tensor, optional): 图级别或节点级别的真实标签数据，
            可以是任意形状，默认值为None。
        init_data (Data, optional): 初始数据对象，用于继承其属性，
            默认值为None。
        **kwargs (optional): 其他附加属性。
    """

    def __init__(self, name, 
                  init_data: Optional[Data] = None, **kwargs):
        """
        DAG类的构造函数。

        参数:
            name (str): DAG的名称。
            init_data (Optional[Data]): 可选的数据对象。
            **kwargs: 其他关键字参数。

        返回值:
            无。
        """
        super().__init__()
        self.name = name

        # if init_data is not None:
        #     self.inherit_attributes(init_data)
        self.data = init_data
        self.g_num = self.data.y.shape[0]
        self.START_TYPE = 0 
        self.END_TYPE = 1
        """
        根据DAG的名称设置不同的顶点类型数和最大节点数。
        """
        if self.name == 'NA_6':
            self.num_vertex_type =6
            self.max_n = 8
        elif self.name == 'NA_12':
            self.num_vertex_type = 12
            self.max_n = 14
        elif self.name == 'BN':
            self.num_vertex_type = 8
            self.max_n = 10  
    


    def inherit_attributes(self, datalist: Data):
        for _ ,data in enumerate(datalist):
            for k in data.to_dict().keys():
                if k not in self.to_dict().keys():
                    setattr(self, k, getattr(data, k))
    
