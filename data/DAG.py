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

    def __init__(self, name, 
                  init_data: Optional[Data] = None, **kwargs):
        super().__init__()
        self.name = name

        # if init_data is not None:
        #     self.inherit_attributes(init_data)
        self.data = init_data
        self.g_num = self.data.y.shape[0]
        self.START_TYPE = 0 
        self.END_TYPE = 1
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
    
