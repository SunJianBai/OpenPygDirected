import torch
import numpy as np
import numpy

# dagnnPreprocessor
# 使用方法：不需要额外指定超参数维度，只要保证：输入的graph是torch.geometric对象
# graph是DAG，graph有edge_index_dag和num_nodes这2个属性

# add_order_info_01(pyg_graph)
# 函数本身是callable的对象，根据面向对象编程的原则，直接将其作为指针参数传递进去即可。


def top_sort(edge_index, graph_size):

    node_ids = numpy.arange(graph_size, dtype=int)

    node_order = numpy.zeros(graph_size, dtype=int)
    unevaluated_nodes = numpy.ones(graph_size, dtype=bool)

    parent_nodes = edge_index[0]
    child_nodes = edge_index[1]

    n = 0
    while unevaluated_nodes.any():
        # Find which parent nodes have not been evaluated
        unevaluated_mask = unevaluated_nodes[parent_nodes]
        if(unevaluated_mask.shape==()):
            unevaluated_mask=np.array([unevaluated_mask])
        # Find the child nodes of unevaluated parents
        unready_children = child_nodes[unevaluated_mask]

        # Mark nodes that have not yet been evaluated
        # and which are not in the list of children with unevaluated parent nodes
        nodes_to_evaluate = unevaluated_nodes & ~numpy.isin(node_ids, unready_children)

        node_order[nodes_to_evaluate] = n
        unevaluated_nodes[nodes_to_evaluate] = False

        n += 1

    return torch.from_numpy(node_order).long()


def add_order_info_01(graph):

    l0 = top_sort(graph.edge_index_dag, graph.num_nodes)
    ei2 = torch.LongTensor([list(graph.edge_index_dag[1]), list(graph.edge_index_dag[0])])
    l1 = top_sort(ei2, graph.num_nodes)
    ns = torch.LongTensor([i for i in range(graph.num_nodes)])

    # graph.__setattr__("bi_layer_idx0", l0)
    # graph.__setattr__("bi_layer_index0", ns)
    # graph.__setattr__("bi_layer_idx1", l1)
    # graph.__setattr__("bi_layer_index1", ns)
    assert_order(graph.edge_index_dag, l0, ns)
    assert_order(ei2, l1, ns)

    immut_attr_dict = {
        "bi_layer_idx0": l0,
        "bi_layer_index0": ns,
        "bi_layer_idx1": l1,
        "bi_layer_index1": ns
    }
    return  immut_attr_dict


def assert_order(edge_index, o, ns):
    # already processed
    proc = []
    for i in range(max(o)+1):
        # nodes in position i in order
        l = o == i
        l = ns[l].tolist()
        for n in l:
            # predecessors
            ps = edge_index[0][edge_index[1] == n].tolist()
            for p in ps:
                assert p in proc
        proc += l

dagnnPreprocessor = add_order_info_01

