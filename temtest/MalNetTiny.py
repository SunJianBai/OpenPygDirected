# MalNetTiny
from torch_geometric.datasets import MalNetTiny
import os.path as osp
from torch_geometric.utils import is_undirected
from torch_geometric.utils.convert import to_networkx, from_networkx
import networkx.algorithms.dag as nxdag


root_path =  osp.join(osp.dirname(osp.realpath(__file__)), '..', 'data')  # 替换为你的数据集存储路径
dataset = MalNetTiny(root_path)

print("Number of graphs in the MalNetTiny dataset:", len(dataset))
graph_data = dataset[36]
print("graph_data节点个数：", graph_data.num_nodes)

is_undirected_graph = is_undirected(graph_data.edge_index)
print("是无向图？：", is_undirected_graph)

nxG = to_networkx(graph_data , to_undirected=False)
nxdag.is_directed_acyclic_graph(nxG)
print("是DAG? : ",nxdag.is_directed_acyclic_graph(nxG))

import networkx as nx
# graph_data中求其中最小的节点数>=2的强连通分量
for i, gdata in enumerate(dataset):
    nxG = to_networkx(gdata , to_undirected=False)
    components = list(sorted(nx.strongly_connected_components(nxG), key=len, reverse=True)) # 强连通分量
    if len(components[0]) >= 2:
        print("第",i,"个图最大的强连通分量的节点数：", len(components[0]))
        



# 打印图的所有属性
print(dataset)

# # 打印图中平均节点数，平均度数
# total_num_nodes = 0
# total_num_edges = 0
# for gdata in dataset:
#     total_num_nodes += gdata.num_nodes
#     total_num_edges += gdata.num_edges
# print("平均节点数：", total_num_nodes / len(dataset))
# print("平均边数：", total_num_edges / len(dataset))
