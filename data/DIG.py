from typing import Union, List, Optional

import torch
from torch_geometric.typing import OptTensor
from torch_geometric.utils import to_scipy_sparse_matrix, is_undirected
from torch_geometric.data import Data
import scipy.sparse as sp
import numpy as np
from torch import FloatTensor, LongTensor
from sklearn.preprocessing import StandardScaler
from torch_geometric.utils import degree

class DIG(Data):
    r"""A data object describing a  directed graph.

    Args:
        x (Tensor, optional): Node feature matrix with shape :obj:`[num_nodes,
            num_node_features]`. (default: :obj:`None`)
        edge_index (LongTensor, optional): Graph connectivity in COO format
            with shape :obj:`[2, num_edges]`. (default: :obj:`None`)
        edge_weight (Tensor, optional): Edge weights with shape
            :obj:`[num_edges,]`. (default: :obj:`None`)
        y (Tensor, optional): Graph-level or node-level ground-truth labels
            with arbitrary shape. (default: :obj:`None`)
        init_data (Data, optional): Initial data object, whose attributes will be inherited. (default: :obj:`None`)
        **kwargs (optional): Additional attributes.
    """

    def __init__(self, x: OptTensor = None, edge_index: OptTensor = None,
                 edge_weight: OptTensor = None, y: OptTensor = None, adj: OptTensor = None,
                 num_nodes: int = None, num_classes: int = None, isSplit : bool =False, init_data: Optional[Data] = None, **kwargs):
        if x ==None:
            self.node_feature_gen()    
        super().__init__(x=x, edge_index=edge_index,
                         edge_weight= edge_weight, y=y, isSplit=isSplit
                         **kwargs)

        if init_data is not None:
            self.inherit_attributes(init_data)
            
        if self.isSplit == False:
            
            pass

    @property
    def is_directed(self) -> bool:
        return not is_undirected(self.edge_index, self.edge_weight)

    @property
    def is_weighted(self) -> bool:
        return bool(self.edge_weight.max() != self.edge_weight.min())


    def node_feature_gen(self):
        edge_index = self.edge_index
        n = self.num_nodes
        # 计算每个节点的出度和入度
        out_degree = degree(edge_index[0],n , dtype=torch.float)
        in_degree = degree(edge_index[1],n , dtype=torch.float)

        # 将出度和入度作为新的特征添加到x中
        # 这里我们假设x已经是存在的节点特征矩阵
        x = torch.cat([out_degree.view(-1, 1), in_degree.view(-1, 1)], dim=1)

        # 更新Data对象
        self.x = x
    
    def node_label_gen(self):
        
        
        pass
    
    def node_split(self):
        
        pass
    
    
    def link_split(self):
        
        pass

    def inherit_attributes(self, data: Data):
        for k in data.to_dict().keys():
            if k not in self.to_dict().keys():
                setattr(self, k, getattr(data, k))
                
