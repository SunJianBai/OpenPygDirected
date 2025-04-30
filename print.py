import pickle
import numpy as np
import torch
from torch import Tensor
from scipy.sparse import csr_matrix


def load_and_analyze_dirgraph(file_path):
    try:
        # 读取文件
        with open(file_path, "rb") as f:
            dir_graph = pickle.load(f)
        
        print("\n=== 数据加载成功 ===")
        
        # 打印基础信息
        print(f"\n[图统计] 节点数: {dir_graph.nb_nodes}, 边数: {dir_graph.nb_edges}, 类别数: {dir_graph.nb_classes}")

        # 节点特征
        if dir_graph.features is not None:
            if isinstance(dir_graph.features, (np.ndarray, torch.Tensor)):
                print(f"\n[节点特征] 形状: {dir_graph.features.shape} | 类型: {type(dir_graph.features)}")
            else:
                print(f"\n[节点特征] 长度: {len(dir_graph.features)} | 类型: {type(dir_graph.features)}")

        # 边信息
        row = dir_graph.edge.row
        col = dir_graph.edge.col
        edge_weight = dir_graph.edge.edge_weight
        
        print(f"\n[边索引]")
        print(f"row 形状: {_get_shape(row)} | 类型: {type(row)}")
        print(f"col 形状: {_get_shape(col)} | 类型: {type(col)}")
        print(f"edge_index 内容: {dir_graph.edge_index}")  # 如果 edge_index 是特殊结构
        
        if edge_weight is not None:
            print(f"\n[边权重] 形状: {_get_shape(edge_weight)} | 类型: {type(edge_weight)}")

        # 邻接矩阵
        if dir_graph.adj is not None:
            print("\n[邻接矩阵]")
            if isinstance(dir_graph.adj, (np.ndarray, torch.Tensor)):
                print(f"稠密矩阵形状: {dir_graph.adj.shape}")
            elif "scipy.sparse" in str(type(dir_graph.adj)):
                print(f"稀疏矩阵形状: {dir_graph.adj.shape} (非零元素: {dir_graph.adj.nnz})")
            else:
                print(f"未知矩阵类型: {type(dir_graph.adj)}")

    except FileNotFoundError:
        print(f"错误: 文件 {file_path} 不存在!")
    except pickle.UnpicklingError:
        print("错误: 文件格式不兼容或损坏!")
    except Exception as e:
        print(f"未知错误: {str(e)}")
        
def _get_shape(data):
    """通用形状获取函数"""
    if isinstance(data, (np.ndarray, torch.Tensor)):
        return data.shape
    elif isinstance(data, list):
        return (len(data),)
    else:
        return "N/A"

if __name__ == "__main__":
    file_path = "/home/ai/jyhan/benchmark/OpenPygDirected/dataset/migration/processed/migration.dirgraph"
    load_and_analyze_dirgraph(file_path)