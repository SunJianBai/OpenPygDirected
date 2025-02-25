import networkx as nx
import numpy as np

sizes = [75, 75, 300]
# 把每个块作为一个节点，构成一个新的图，则probs就是这个新的图的邻接矩阵，
# 表示块间节点之间加边的概率
probs = [[0.25, 0.05, 0.02], [0.05, 0.35, 0.07], [0.02, 0.07, 0.40]]
g = nx.stochastic_block_model(sizes, probs, seed=0)
len(g)
# 450
H = nx.quotient_graph(g, g.graph["partition"], relabel=True)
for v in H.nodes(data=True):
    print(round(v[1]["density"], 3))
# 0.245
# 0.348
# 0.405
for v in H.edges(data=True):
    print(round(1.0 * v[2]["weight"] / (sizes[v[0]] * sizes[v[1]]), 3))
# 0.051
# 0.022
# 0.07