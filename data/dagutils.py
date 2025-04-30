import argparse
import random
import igraph
import numpy
import torch
import tqdm
import zipfile
from torch_geometric.data import Data
from ogb.io.read_graph_raw import read_csv_graph_raw, read_csv_heterograph_raw, read_binary_graph_raw, read_binary_heterograph_raw
cmd_opt = argparse.ArgumentParser()
graph_args, _ = cmd_opt.parse_known_args()

def load_ENAS_graphs(name, n_types=6, fmt='igraph', rand_seed=0, with_y=True, burn_in=1000):
    # load ENAS format NNs to igraphs or tensors
    g_list = []
    max_n = 0  # maximum number of nodes
    with open('data/%s.txt' % name, 'r') as f:
        for i, row in enumerate(tqdm(f)):
            if i < burn_in:
                continue
            if row is None:
                break
            if with_y:
                row, y = eval(row)
            else:
                row = eval(row)
                y = 0.0
            if fmt == 'igraph':
                g, n = decode_ENAS_to_igraph(row)
            elif fmt == 'string':
                g, n = decode_ENAS_to_tensor(row, n_types)
            max_n = max(max_n, n)
            g_list.append((g, y)) 
    graph_args.num_vertex_type = n_types + 2  # original types + start/end types
    graph_args.max_n = max_n  # maximum number of nodes
    graph_args.START_TYPE = 0  # predefined start vertex type
    graph_args.END_TYPE = 1 # predefined end vertex type
    ng = len(g_list)
    print('# node types: %d' % graph_args.num_vertex_type)
    print('maximum # nodes: %d' % graph_args.max_n)
    random.Random(rand_seed).shuffle(g_list)
    return g_list[:int(ng*0.9)], g_list[int(ng*0.9):], graph_args


def one_hot(idx, length):
    idx = torch.LongTensor([idx]).unsqueeze(0)
    x = torch.zeros((1, length)).scatter_(1, idx, 1)
    return x


def decode_ENAS_to_tensor(row, n_types):
    n_types += 2  # add start_type 0, end_type 1
    if type(row) == str:
        row = eval(row)  # convert string to list of lists
    n = len(row)  # n+2 is the real number of vertices in the DAG
    g = []
    # ignore start vertex
    for i, node in enumerate(row):
        node_type = node[0] + 2  # assign 2, 3, ... to other types
        type_feature = one_hot(node_type, n_types)
        if i == 0:
            edge_feature = torch.zeros(1, n+1)  # a node will have at most n+1 connections
        else:
            edge_feature = torch.cat([torch.FloatTensor(node[1:]).unsqueeze(0), 
                                     torch.zeros(1, n+1-i)], 1)  # pad zeros
        edge_feature[0, i] = 1 # ENAS node always connects from the previous node
        g.append(torch.cat([type_feature, edge_feature], 1))
    # process the output node
    node_type = 1
    type_feature = one_hot(node_type, n_types)
    edge_feature = torch.zeros(1, n+1)
    edge_feature[0, n] = 1  # output node only connects from the final node in ENAS
    g.append(torch.cat([type_feature, edge_feature], 1))
    return torch.cat(g, 0).unsqueeze(0), n+2


def decode_ENAS_to_igraph(row):
    if type(row) == str:
        row = eval(row)  # convert string to list of lists
    n = len(row)
    g = igraph.Graph(directed=True)
    g.add_vertices(n+2)
    g.vs[0]['type'] = 0  # input node
    for i, node in enumerate(row):
        g.vs[i+1]['type'] = node[0] + 2  # assign 2, 3, ... to other types
        g.add_edge(i, i+1)  # always connect from last node
        for j, edge in enumerate(node[1:]):
            if edge == 1:
                g.add_edge(j, i+1)
    g.vs[n+1]['type'] = 1  # output node
    g.add_edge(n, n+1)
    # note that the nodes 0, 1, ... n+1 are in a topological order
    return g, n+2

def load_BN_graphs(name, n_types=8, fmt='igraph', rand_seed=0, with_y=True):
    # load raw Bayesian network strings to igraphs or tensors
    g_list = []
    max_n = 0
    with open('data/%s.txt' % name, 'r') as f:
        for i, row in enumerate(tqdm(f)):
            if row is None:
                break
            if with_y:
                row, y = eval(row)
            else:
                row = eval(row)
                y = 0.0
            if fmt == 'igraph':
                g, n = decode_BN_to_igraph(row)
            elif fmt == 'string':
                g, n = decode_BN_to_tensor(row, n_types)
            max_n = max(max_n, n)
            assert(max_n == n)  # all BNs should have the same node number
            g_list.append((g, y)) 

    graph_args.num_class = 1  # how many classes of graphs
    graph_args.num_vertex_type = n_types + 2  # how many vertex types
    graph_args.max_n = max_n  # maximum number of nodes
    graph_args.START_TYPE = 0  # predefined start vertex type
    graph_args.END_TYPE = 1 # predefined end vertex type
    ng = len(g_list)
    print('# classes: %d' % graph_args.num_class)
    print('# node types: %d' % graph_args.num_vertex_type)
    print('maximum # nodes: %d' % graph_args.max_n)
    random.Random(rand_seed).shuffle(g_list)
    return g_list[:int(ng*0.9)], g_list[int(ng*0.9):], graph_args


def decode_BN_to_tensor(row, n_types):
    n_types += 2  # add start_type 0, end_type 1
    if type(row) == str:
        row = eval(row)  # convert string to list of lists
    n = len(row)  # n+2 is the real number of vertices in the DAG
    g = []
    end_vertices = [True] * n
    # ignore start vertex
    for i, node in enumerate(row):
        node_type = node[0] + 2  # convert 0, 1, 2... to 2, 3, 4...
        type_feature = one_hot(node_type, n_types)
        edge_feature = torch.zeros(1, n+1)  # a node will have at most n+1 connections
        if sum(node[1:]) == 0:  # if no connections from previous nodes, connect from input
            edge_feature[0, 0] = 1
        else:
            for j, edge in enumerate(node[1:]):
                if edge == 1:
                    edge_feature[0, j+1] = 1
                    end_vertices[j] = False
        g.append(torch.cat([type_feature, edge_feature], 1))
    # output node
    node_type = 1
    type_feature = one_hot(node_type, n_types)
    edge_feature = torch.zeros(1, n+1)
    for j, flag in enumerate(end_vertices):  # connect all loose-end vertices to the output node
        if flag == True:
            edge_feature[0, j+1] = 1
    g.append(torch.cat([type_feature, edge_feature], 1))
    return torch.cat(g, 0).unsqueeze(0), n+2


def decode_BN_to_igraph(row):
    if type(row) == str:
        row = eval(row)  # convert string to list of lists
    n = len(row)
    g = igraph.Graph(directed=True)
    g.add_vertices(n+2)
    g.vs[0]['type'] = 0  # input node
    for i, node in enumerate(row):
        cur_type = node[0] + 2
        g.vs[i+1]['type'] = cur_type
        if sum(node[1:]) == 0:  # if no connections from previous nodes, connect from input
            g.add_edge(0, i+1)
        else:
            for j, edge in enumerate(node[1:]):
                if edge == 1:
                    g.add_edge(j+1, i+1)
    g.vs[n+1]['type'] = 1  # output node
    end_vertices = [v.index for v in g.vs.select(_outdegree_eq=0) if v.index != n+1]
    for j in end_vertices:  # connect all loose-end vertices to the output node
        g.add_edge(j, n+1)
    return g, n+2
def maybe_log(path, log=True):
    if log:
        print('Extracting', path)
        
def extract_zip(path, folder, log=True):
    r"""Extracts a zip archive to a specific folder.
    Args:
        path (string): The path to the tar archive.
        folder (string): The folder.
        log (bool, optional): If :obj:`False`, will not print anything to the
            console. (default: :obj:`True`)
    """
    maybe_log(path, log)
    with zipfile.ZipFile(path, 'r') as f:
        f.extractall(folder)



def covntx2pyg(graph_list):
    data_list = []
    for idx, graph in enumerate(graph_list):
                edge_list = graph[0].get_edgelist()
                num_n = graph[0].vcount()
                label = graph[1]
                num_node = graph[2]
                edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
                if "type" in graph[0].vertex_attributes():
                    features = torch.tensor(graph[0].vs["type"], dtype=torch.float)
                else:
                    features = torch.zeros(num_n)
                data = Data(x = features, edge_index = edge_index, y = label, num_node = num_node)
                data_list.append(data)   
    return data_list     
# def read_graph_pyg(raw_dir, add_inverse_edge = False, additional_node_files = [], additional_edge_files = [], binary = False):

#     if binary:
#         # npz
#         graph_list = read_binary_graph_raw(raw_dir, add_inverse_edge)
#     else:
#         # csv
#         graph_list = read_csv_graph_raw(raw_dir, add_inverse_edge, additional_node_files = additional_node_files, additional_edge_files = additional_edge_files)
    
#     pyg_graph_list = []

#     print('Converting graphs into PyG objects...')

#     for graph in tqdm(graph_list):
#         g = Data()
#         g.__num_nodes__ = graph['num_nodes']
#         g.edge_index = torch.from_numpy(graph['edge_index'])

#         del graph['num_nodes']
#         del graph['edge_index']

#         if graph['edge_feat'] is not None:
#             g.edge_attr = torch.from_numpy(graph['edge_feat'])
#             del graph['edge_feat']

#         if graph['node_feat'] is not None:
#             g.x = torch.from_numpy(graph['node_feat'])
#             del graph['node_feat']

#         for key in additional_node_files:
#             g[key] = torch.from_numpy(graph[key])
#             del graph[key]

#         for key in additional_edge_files:
#             g[key] = torch.from_numpy(graph[key])
#             del graph[key]

#         pyg_graph_list.append(g)

#         # add_order_info_01(g)  # DAGNN
#         # length of longest path
#         # layer ids start with 0 so max, gives actual path length and -1 is not necessary
#         # g.len_longest_path = float(torch.max(g._bi_layer_idx0).item())

#     return pyg_graph_list

# # to be able to use pyg's batch split everything into 1-dim tensors
# def add_order_info_01(graph):

#     l0 = top_sort(graph.edge_index, graph.num_nodes)
#     ei2 = torch.LongTensor([list(graph.edge_index[1]), list(graph.edge_index[0])])
#     l1 = top_sort(ei2, graph.num_nodes)
#     ns = torch.LongTensor([i for i in range(graph.num_nodes)])

#     graph.__setattr__("bi_layer_idx0", l0)
#     graph.__setattr__("bi_layer_index0", ns)
#     graph.__setattr__("bi_layer_idx1", l1)
#     graph.__setattr__("bi_layer_index1", ns)

#     assert_order(graph.edge_index, l0, ns)
#     assert_order(ei2, l1, ns)


# def assert_order(edge_index, o, ns):
#     # already processed
#     proc = []
#     for i in range(max(o)+1):
#         # nodes in position i in order
#         l = o == i
#         l = ns[l].tolist()
#         for n in l:
#             # predecessors
#             ps = edge_index[0][edge_index[1] == n].tolist()
#             for p in ps:
#                 assert p in proc
#         proc += l
        
# def top_sort(edge_index, graph_size):

#     node_ids = numpy.arange(graph_size, dtype=int)

#     node_order = numpy.zeros(graph_size, dtype=int)
#     unevaluated_nodes = numpy.ones(graph_size, dtype=bool)

#     parent_nodes = edge_index[0]
#     child_nodes = edge_index[1]

#     n = 0
#     while unevaluated_nodes.any():
#         # Find which parent nodes have not been evaluated
#         unevaluated_mask = unevaluated_nodes[parent_nodes]

#         # Find the child nodes of unevaluated parents
#         unready_children = child_nodes[unevaluated_mask]

#         # Mark nodes that have not yet been evaluated
#         # and which are not in the list of children with unevaluated parent nodes
#         nodes_to_evaluate = unevaluated_nodes & ~numpy.isin(node_ids, unready_children)

#         node_order[nodes_to_evaluate] = n
#         unevaluated_nodes[nodes_to_evaluate] = False

#         n += 1

#     return torch.from_numpy(node_order).long()


