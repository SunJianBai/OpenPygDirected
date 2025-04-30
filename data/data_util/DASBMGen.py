

"""Generators for classes of graphs used in studying social networks."""
import itertools
import math
import networkx as nx
from networkx.utils import py_random_state


__all__ = [
    "caveman_graph",
    "connected_caveman_graph",
    "relaxed_caveman_graph",
    "random_partition_graph",
    "planted_partition_graph",
    "gaussian_random_partition_graph",
    "ring_of_cliques",
    "windmill_graph",
    "stochastic_acyclic_block_model",
    "LFR_benchmark_graph",
]


# 第3个参数会被转化为随机数生成器，如果为None，会自动用系统默认的random seed(可能是时间)
@py_random_state("seed")
def stochastic_acyclic_block_model(
    sizes, p, nodelist=None, seed=None, directed=True, selfloops=False, sparse=True, acyclic_in = True, acyclic_out = True, noSkip_connect_flag = True
):
    """Returns a stochastic block model graph.

    This model partitions the nodes in blocks of arbitrary sizes, and places
    edges between pairs of nodes independently, with a probability that depends
    on the blocks.

    Parameters
    ----------
    sizes : list of ints
        Sizes of blocks
    p : list of list of floats
        Element (r,s) gives the density of edges going from the nodes
        of group r to nodes of group s.
        p must match the number of groups (len(sizes) == len(p)),
        and it must be symmetric if the graph is undirected.
    nodelist : list, optional
        The block tags are assigned according to the node identifiers
        in nodelist. If nodelist is None, then the ordering is the
        range [0,sum(sizes)-1].
    seed : integer, random_state, or None (default)
        Indicator of random number generation state.
        See :ref:`Randomness<randomness>`.
    directed : boolean optional, default=False
        Whether to create a directed graph or not.
    selfloops : boolean optional, default=False
        Whether to include self-loops or not.
    sparse: boolean optional, default=True
        Use the sparse heuristic to speed up the generator.
    acyclic_in: boolean, 是否要构造partition内部无环的图,若是，则在partition内部按概率p加边时，只允许从编号小的点到编号大的点加边。
    acyclic_out: boolean, 是否要构造partition之间无环的图，若是，则在不同partition之间的点之间加边时，只允许从编号小的partition到编号大的partition。
    noSkip_connect_flag: boolean, 是否要保证图的相邻聚簇之间的点不能只有跳跃连接，保证聚簇编号大的聚簇中点的depth也大，即对所有i>0的聚簇，编号i聚簇中的点必须有一个编号i或者编号i-1的入边邻居。

    Returns
    -------
    g : NetworkX Graph or DiGraph
        Stochastic block model graph of size sum(sizes)

    Raises
    ------
    NetworkXError
      If probabilities are not in [0,1].
      If the probability matrix is not square (directed case).
      If the probability matrix is not symmetric (undirected case).
      If the sizes list does not match nodelist or the probability matrix.
      If nodelist contains duplicate.

    Examples
    --------
    >>> sizes = [75, 75, 300]
    >>> probs = [[0.25, 0.05, 0.02], [0.05, 0.35, 0.07], [0.02, 0.07, 0.40]]
    >>> g = nx.stochastic_block_model(sizes, probs, seed=0)
    >>> len(g)
    450
    >>> H = nx.quotient_graph(g, g.graph["partition"], relabel=True)
    >>> for v in H.nodes(data=True):
    ...     print(round(v[1]["density"], 3))
    ...
    0.245
    0.348
    0.405
    >>> for v in H.edges(data=True):
    ...     print(round(1.0 * v[2]["weight"] / (sizes[v[0]] * sizes[v[1]]), 3))
    ...
    0.051
    0.022
    0.07

    See Also
    --------
    random_partition_graph
    planted_partition_graph
    gaussian_random_partition_graph
    gnp_random_graph

    References
    ----------
    .. [1] Holland, P. W., Laskey, K. B., & Leinhardt, S.,
           "Stochastic blockmodels: First steps",
           Social networks, 5(2), 109-137, 1983.
    """
    if directed == False:
        print("无环DASBM构建必须是有向图")
        raise NotImplementedError
    # Check if dimensions match
    if len(sizes) != len(p):
        raise nx.NetworkXException("'sizes' and 'p' do not match.")
    # Check for probability symmetry (undirected) and shape (directed)
    for row in p:
        if len(p) != len(row):
            raise nx.NetworkXException("'p' must be a square matrix.")
    # if not directed:
    #     p_transpose = [list(i) for i in zip(*p)]
    #     for i in zip(p, p_transpose):
    #         for j in zip(i[0], i[1]):
    #             if abs(j[0] - j[1]) > 1e-08:
    #                 raise nx.NetworkXException("'p' must be symmetric.")
    # Check for probability range
    for row in p:
        for prob in row:
            if prob < 0 or prob > 1:
                raise nx.NetworkXException("Entries of 'p' not in [0,1].")
    # Check for nodelist consistency
    if nodelist is not None:
        if len(nodelist) != sum(sizes):
            raise nx.NetworkXException("'nodelist' and 'sizes' do not match.")
        if len(nodelist) != len(set(nodelist)):
            raise nx.NetworkXException("nodelist contains duplicate.")
    else:
        nodelist = range(0, sum(sizes))

    # Setup the graph conditionally to the directed switch.
    block_range = range(len(sizes))
    if directed:
        g = nx.DiGraph()
        block_iter = itertools.product(block_range, block_range)#枚举所有可能的块之间的链接
    else:
        g = nx.Graph()
        block_iter = itertools.combinations_with_replacement(block_range, 2)
    # Split nodelist in a partition (list of sets). 这里一定是编号小的partition里的点id比编号大的partition里的点id要小。
    size_cumsum = [sum(sizes[0:x]) for x in range(0, len(sizes) + 1)]
    g.graph["partition"] = [
        set(nodelist[size_cumsum[x] : size_cumsum[x + 1]])
        for x in range(0, len(size_cumsum) - 1)
    ]
    # Setup nodes and graph name
    for block_id, nodes in enumerate(g.graph["partition"]):
        for node in nodes:
            g.add_node(node, block=block_id)# node初始化格式

    g.name = "stochastic_block_model"

    # Test for edge existence
    parts = g.graph["partition"]
    for i, j in block_iter:
        if i == j: # jznote 一个块内部点之间加边，要求part[i] < part[j]的边才能被添加，配合块之间只能从前往后指(可以通过p[i][j]控制)，就能DAG
            if directed:
                if selfloops:
                    edges = itertools.product(parts[i], parts[i])#生成所有可能的边
                else:
                    edges = itertools.permutations(parts[i], 2)#生成所有可能的边，不含自环
            else:
                edges = itertools.combinations(parts[i], 2)
                if selfloops:
                    edges = itertools.chain(edges, zip(parts[i], parts[i]))
            for e in edges:
                if acyclic_in == True:
                    if e[0] > e[1]: # 只允许编号小的点指向编号大的点
                        continue
                if seed.random() < p[i][j]:
                    g.add_edge(*e)
        else: # 不同块之间的边
            edges = itertools.product(parts[i], parts[j])
            # 下面的if和else似乎应该分别缩进才合理。
            if sparse:
                if p[i][j] == 1:  # Test edges cases p_ij = 0 or 1
                    for e in edges:
                        if acyclic_out == True:
                            if e[0] > e[1]:
                                continue
                        g.add_edge(*e)
                elif p[i][j] > 0:
                    while True:
                        try:
                            logrand = math.log(seed.random())
                            skip = math.floor(logrand / math.log(1 - p[i][j]))
                            # consume "skip" edges
                            next(itertools.islice(edges, skip, skip), None)
                            e = next(edges)
                            if acyclic_out == True:
                                if e[0] <= e[1]:
                                    g.add_edge(*e)  # __safe
                            else:
                                g.add_edge(*e)
                        except StopIteration:
                            break
            else:
                for e in edges: # i!=j, 块i和块j之间的所有点对都测试一下，加边
                    if acyclic_out == True:
                        if e[0] > e[1]:
                            continue
                    if seed.random() < p[i][j]:
                        g.add_edge(*e)  # __safe
    if noSkip_connect_flag == True:
        trang = g.reverse(copy=True)
        # 遍历所有点的入边邻接链表
        for n, innbrsdict in trang.adjacency(): # 所有指向headnode的点
            has_connect_in_node_flag = False
            headnodeblockid = g.nodes[n]["block"] # 编号为n的点对应的block编号
            if headnodeblockid == 0:
                continue  
            for nbr, eattr in innbrsdict.items():#遍历所有指向当前节点的节点
                innodeblockid = g.nodes[nbr]["block"]   
                if (innodeblockid == (headnodeblockid - 1)) or   (innodeblockid == (headnodeblockid)):
                    has_connect_in_node_flag = True
                # jztodo    
            if not has_connect_in_node_flag:#逻辑是否合理，0号块会存在孤立点，如果0,3链接而2，3不链接是否需要加边
                g.add_edge(n-1, n)# n-1的节点连接到它
    return g

