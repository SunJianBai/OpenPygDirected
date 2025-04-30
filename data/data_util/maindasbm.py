
# import data.data_util.DASBMGen as DASBMGen
import DASBMGen
import networkx.algorithms.dag as nxdag
import networkx as nx

DASBM_gen_func = DASBMGen.stochastic_acyclic_block_model

# sizes = [10, 20, 30]
# # 把每个块作为一个节点，构成一个新的图，则probs就是这个新的图的邻接矩阵，
# # 表示块间节点之间加边的概率
# probs = [[0.1, 0.05, 0.02], [0, 0.1, 0.01], [0, 0, 0.1]]
#test
sizes = [2, 2, 3, 4]
probs = [[0.1, 0.2, 0.3, 0.4], [0, 0.2, 0, 0.3], [0, 0, 0.3, 0], [0, 0, 0, 0.4]]
g = DASBM_gen_func(sizes, probs,  acyclic_in = True,  acyclic_out = True )#, ensure_connectivity_flag = True)

# print(g.graph["partition"])
print("是DAG? : ",nxdag.is_directed_acyclic_graph(g))

# 检查图是否是弱连通的
# 使用weakly_connected_components方法
weakly_connected_components = list(nx.weakly_connected_components(g))

# 检查是否只有一个弱连通分量，并且包含所有节点
if len(weakly_connected_components) == 1 and set(weakly_connected_components[0]) == set(g.nodes()):
    print("该图是弱连通的。")
else:
    print("该图不是弱连通的。")

print(len(g.graph["partition"]))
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
