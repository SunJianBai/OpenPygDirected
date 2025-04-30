import torch
import torch
import numpy as np
import networkx as nx
import json

from networkx.algorithms import tree
from torch_geometric.utils import negative_sampling, to_undirected, to_scipy_sparse_matrix


# LinkClassification任务工具函数
def accuracy(output, labels):
    pred = output.max(1)[1].type_as(labels)
    correct = pred.eq(labels).double()
    correct = correct.sum()
    return (correct / len(labels)).item()

def link_cls_evaluate(model, val_query_edges, test_query_edges, val_labels, test_labels, device):
    model.eval()
    model.base_model.query_edges = val_query_edges
    val_output = model.model_forward(None, device)
    model.base_model.query_edges = test_query_edges
    test_output = model.model_forward(None, device)
    acc_val = accuracy(val_output, val_labels)
    acc_test = accuracy(test_output, test_labels)
    return acc_val, acc_test

def link_cls_train(model, train_query_edges, train_labels, device, optimizer, loss_fn):
    model.train()
    model.base_model.query_edges = train_query_edges
    optimizer.zero_grad()
    train_output = model.model_forward(None, device)
    loss_train = loss_fn(train_output, train_labels)
    acc_train = accuracy(train_output, train_labels)
    loss_train.backward()
    optimizer.step()
    return loss_train.item(), acc_train

def link_cls_mini_batch_train(model, train_query_edges, train_loader, train_labels, device, optimizer, loss_fn):
    model.train()
    correct_num = 0
    loss_train_sum = 0.
    for batch in train_loader:
        train_idx = torch.unique(train_query_edges[batch].reshape(-1))
        node_idx_map_dict = {train_idx[i].item():i for i in range(len(torch.unique(train_query_edges[batch].reshape(-1))))}
        row,col = train_query_edges[batch].T
        row = torch.tensor([node_idx_map_dict[row[i].item()] for i in range(len(row))])
        col = torch.tensor([node_idx_map_dict[col[i].item()] for i in range(len(col))])
        model.base_model.query_edges = torch.stack((row,col)).T
        train_output = model.model_forward(train_idx, device, train_query_edges[batch])
        loss_train = loss_fn(train_output, train_labels[batch])
        pred = train_output.max(1)[1].type_as(train_labels)
        correct_num += pred.eq(train_labels[batch]).double().sum()
        loss_train_sum += loss_train.item()
        optimizer.zero_grad()
        loss_train.backward()
        optimizer.step()

    loss_train = loss_train_sum / len(train_loader)
    acc_train = correct_num / len(train_query_edges)

    return loss_train, acc_train.item()

def link_cls_mini_batch_evaluate(model, val_query_edges, val_loader, test_query_edges, test_loader, val_labels, test_labels, device):
    model.eval()
    correct_num_val, correct_num_test = 0, 0
    for batch in val_loader:
        val_idx = torch.unique(val_query_edges[batch].reshape(-1))
        node_idx_map_dict = {val_idx[i].item():i for i in range(len(torch.unique(val_query_edges[batch].reshape(-1))))}
        row,col = val_query_edges[batch].T
        row = torch.tensor([node_idx_map_dict[row[i].item()] for i in range(len(row))])
        col = torch.tensor([node_idx_map_dict[col[i].item()] for i in range(len(col))])
        model.base_model.query_edges = torch.stack((row,col)).T
        val_output = model.model_forward(val_idx, device, val_query_edges[batch])
        pred = val_output.max(1)[1].type_as(val_labels)
        correct_num_val += pred.eq(val_labels[batch]).double().sum()
    acc_val = correct_num_val / len(val_query_edges)
    
    
    
    
    
def undirected_label2directed_label(adj, edge_pairs, task, directed_graph=True, signed_directed=False):
    if len(edge_pairs) == 0:
        return np.array([]), np.array([]), np.array([]), np.array([])
    labels = -np.ones(len(edge_pairs), dtype=np.int32)
    new_edge_pairs = np.array(list(map(list, edge_pairs)))
    edge_pairs = np.array(list(map(list, edge_pairs)))
    if signed_directed:
        directed_pos = (
            np.array(adj[edge_pairs[:, 0], edge_pairs[:, 1]]).flatten() > 0).tolist()
        directed_neg = (
            np.array(adj[edge_pairs[:, 0], edge_pairs[:, 1]]).flatten() < 0).tolist()
        inversed_pos = (
            np.array(adj[edge_pairs[:, 1], edge_pairs[:, 0]]).flatten() > 0).tolist()
        inversed_neg = (
            np.array(adj[edge_pairs[:, 1], edge_pairs[:, 0]]).flatten() < 0).tolist()
        undirected_pos = np.logical_and(directed_pos, inversed_pos)
        undirected_neg = np.logical_and(directed_neg, inversed_neg)
        undirected_pos_neg = np.logical_and(directed_pos, inversed_neg)
        undirected_neg_pos = np.logical_and(directed_neg, inversed_pos)
        directed_pos = list(map(tuple, edge_pairs[directed_pos].tolist()))
        directed_neg = list(map(tuple, edge_pairs[directed_neg].tolist()))
        inversed_pos = list(map(tuple, edge_pairs[inversed_pos].tolist()))
        inversed_neg = list(map(tuple, edge_pairs[inversed_neg].tolist()))
        undirected = np.logical_or(np.logical_or(np.logical_or(undirected_pos, undirected_neg), undirected_pos_neg), undirected_neg_pos)
        undirected = list(map(tuple, edge_pairs[np.array(undirected)].tolist()))
        edge_pairs = list(map(tuple, edge_pairs.tolist()))
        negative = np.array(
            list(set(edge_pairs) - set(directed_pos) - set(inversed_pos) - set(directed_neg) - set(inversed_neg)))
        directed_pos = np.array(list(set(directed_pos) - set(undirected)))
        inversed_pos = np.array(list(set(inversed_pos) - set(undirected)))
        directed_neg = np.array(list(set(directed_neg) - set(undirected)))
        inversed_neg = np.array(list(set(inversed_neg) - set(undirected)))
        directed = np.vstack([directed_pos, directed_neg])
        undirected = np.array(undirected)
        new_edge_pairs = directed
        new_edge_pairs = np.vstack([new_edge_pairs, new_edge_pairs[:, [1, 0]]])
        new_edge_pairs = np.vstack([new_edge_pairs, negative])
        labels = np.vstack([np.zeros((len(directed_pos), 1), dtype=np.int32),
                            np.ones((len(directed_neg), 1), dtype=np.int32)])
        labels = np.vstack([labels, 2 * np.ones((len(directed_pos), 1), dtype=np.int32),
                            3 * np.ones((len(directed_neg), 1), dtype=np.int32)])
        labels = np.vstack(
            [labels, 4*np.ones((len(negative), 1), dtype=np.int32)])
        label_weight = np.vstack([np.array(adj[directed_pos[:, 0], directed_pos[:, 1]]).flatten()[:, None],
                                np.array(adj[directed_neg[:, 0], directed_neg[:, 1]]).flatten()[:, None]])
        label_weight = np.vstack([label_weight, label_weight])
        label_weight = np.vstack(
            [label_weight, np.zeros((len(negative), 1), dtype=np.int32)])
        assert label_weight[labels==0].min() > 0
        assert label_weight[labels==1].max() < 0
        assert label_weight[labels==2].min() > 0
        assert label_weight[labels==3].max() < 0
        assert label_weight[labels==4].mean() == 0
    elif directed_graph:
        directed = (np.abs(
            np.array(adj[edge_pairs[:, 0], edge_pairs[:, 1]]).flatten()) > 0).tolist()  # 稀疏矩阵 adj 中提取边 (u, v) 的值。如果边 (u, v) 存在，值为非零；否则为零。directed 是一个布尔列表，表示边 (u, v) 是否存在。tips：directed，benchmark这里的很像源代码的inversed
        inversed = (np.abs(
            np.array(adj[edge_pairs[:, 1], edge_pairs[:, 0]]).flatten()) > 0).tolist()  # 反转的结果，benchmark这里的很像源代码的directed
        undirected = np.logical_and(directed, inversed) # 检测边 (u, v) 和 (v, u) 是否同时存在。如果同时存在，则认为边是无向边
        directed = list(map(tuple, edge_pairs[directed].tolist()))  # edge_pairs[directed]：根据 directed 布尔列表，提取所有有向边 (u, v)。转换为元组列表（如 [(u, v), ...]）
        inversed = list(map(tuple, edge_pairs[inversed].tolist()))  # edge_pairs[inversed]：根据 inversed 布尔列表，提取所有反向边 (v, u)。转换为元组列表。
        undirected = list(map(tuple, edge_pairs[undirected].tolist()))  # edge_pairs[undirected]：根据 undirected 布尔列表，提取所有无向边。转换为元组列表。
        edge_pairs = list(map(tuple, edge_pairs.tolist()))  # edge_pairs.tolist()：将所有边对转换为元组列表（如 [(u, v), ...]）。
        negative = np.array(
            list(set(edge_pairs) - set(directed) - set(inversed)))  # set(edge_pairs) - set(directed) - set(inversed)：检测边对 (u, v) 是否既不属于有向边，也不属于反向边。这些边称为负边，即在 adj 中完全不存在的边。
        directed = np.array(list(set(directed) - set(undirected)))  # set(directed) - set(undirected)：去掉所有无向边，保留纯有向边。tips：这里的directed很奇怪，大多数都是节点自己和自己相连了，源代码不是这样的,它更像源代码的inversed
        inversed = np.array(list(set(inversed) - set(undirected)))  # set(inversed) - set(undirected)：去掉所有无向边，保留纯反向边。
        # new_edge_pairs = inversed   # 原本是directed
        new_edge_pairs = directed
        new_edge_pairs = np.vstack([new_edge_pairs, new_edge_pairs[:, [1, 0]]])
        new_edge_pairs = np.vstack([new_edge_pairs, negative])  # 最终的 new_edge_pairs 是去掉无向边后的纯有向边集合。
        labels = np.zeros((len(directed), 1), dtype=np.int32)   # 这里的inversed在源代码里应该是directed，这里不知道为什么反了，directed和inversed互换了
        labels = np.vstack([labels, np.ones((len(directed), 1), dtype=np.int32)])   # 这里的inversed也是
        labels = np.vstack(
            [labels, 2*np.ones((len(negative), 1), dtype=np.int32)])
        label_weight = np.array(adj[directed[:, 0], directed[:, 1]]).flatten()[:, None] #这里的inversed也是
        # 不知道为什么上面这一行生成出来的label_weight全是0，说明inversed里面所有的边在adj里都是不存在的
        label_weight = np.vstack([label_weight, label_weight])
        label_weight = np.vstack(
            [label_weight, np.zeros((len(negative), 1), dtype=np.int32)])
        assert abs(label_weight[labels==0]).min() > 0
        assert abs(label_weight[labels==1]).min() > 0
        assert label_weight[labels==2].mean() == 0
    else:
        undirected = []
        neg_edges = (
            np.abs(np.array(adj[edge_pairs[:, 0], edge_pairs[:, 1]]).flatten()) == 0)
        labels = np.ones(len(edge_pairs), dtype=np.int32)
        labels[neg_edges] = 2
        new_edge_pairs = edge_pairs
        label_weight = np.array(
            adj[edge_pairs[:, 0], edge_pairs[:, 1]]).flatten()
        labels[label_weight < 0] = 0
        if adj.data.min() < 0: # signed graph
            assert label_weight[labels==0].max() < 0
        assert label_weight[labels==1].min() > 0
        assert label_weight[labels==2].mean() == 0
    if task == 'existence':
        labels[labels == 1] = 0
        labels[labels == 2] = 1
        assert label_weight[labels == 1].mean() == 0
        assert abs(label_weight[labels == 0]).min() > 0
    return new_edge_pairs, labels.flatten(), label_weight.flatten(), undirected
    
def link_class_split(edge_index, A, 
                    cache_edge_split, edge_split_id,
                    size=None,
                    splits=10, 
                    prob_test=0.15, prob_val=0.05, 
                    task='direction',   # task = self.edge_split = 'three_class_digraph'
                    seed=0, 
                    maintain_connect=True,
                    ratio=1.0):
    # cache_edge_split = "./datasets/directed/unweighted/pygsd/citeseerdir/raw/citeseerdir-edge-splits"
    cache_edge_split = cache_edge_split + "-" + task    # cache_edge_split = "./datasets/directed/unweighted/pygsd/citeseerdir/raw/citeseerdir-edge-splits-three_class_digraph"
    try:
        cache_edge_split_npy = cache_edge_split + ".npy"    # "./datasets/directed/unweighted/pygsd/citeseerdir/raw/citeseerdir-edge-splits-three_class_digraph.npy"
        split_full = np.load(cache_edge_split_npy, allow_pickle=True)   # 似乎在这里加载失败了，跳转到except了
        split_full = dict(enumerate(split_full.flatten(), 1))[1]
        observed_edge_idx = split_full[edge_split_id]['graph']
        observed_edge_weight = split_full[edge_split_id]['weights']
        train_edge_pairs_idx = split_full[edge_split_id]['train']['edges']
        val_edge_pairs_idx = split_full[edge_split_id]['val']['edges']
        test_edge_pairs_idx = split_full[edge_split_id]['test']['edges']
        train_edge_pairs_label = split_full[edge_split_id]['train']['label']
        val_edge_pairs_label = split_full[edge_split_id]['val']['label']
        test_edge_pairs_label = split_full[edge_split_id]['test']['label']
    except:
        print("Execute Edge split, it may take a while...")
        edge_index = edge_index.cpu()
        row, col = edge_index[0], edge_index[1]
        if size is None:
            size = int(max(torch.max(row), torch.max(col))+1)
        len_val = int(prob_val*len(row))
        len_test = int(prob_test*len(row))
        if task not in ["existence", "direction", 'three_class_digraph']:
            pos_ratio = (A>0).sum()/len(A.data)
            neg_ratio = 1 - pos_ratio
            len_val_pos = int(np.around(prob_val*len(row)*pos_ratio))
            len_val_neg = int(np.around(prob_val*len(row)*neg_ratio))
            len_test_pos = int(np.around(prob_test*len(row)*pos_ratio))
            len_test_neg = int(np.around(prob_test*len(row)*neg_ratio))
        undirect_edge_index = to_undirected(edge_index)
        neg_edges = negative_sampling(undirect_edge_index, num_neg_samples=len(
            edge_index.T), force_undirected=False).numpy().T
        neg_edges = map(tuple, neg_edges)
        neg_edges = list(neg_edges)
        all_edge_index = edge_index.T.tolist()
        A_undirected = to_scipy_sparse_matrix(undirect_edge_index)
        if maintain_connect:
            assert ratio == 1, "ratio should be 1.0 if maintain_connect=True"
            G = nx.from_scipy_sparse_array( # 修改，原为from_scipy_sparse_matrix
                A_undirected, create_using=nx.Graph, edge_attribute='weight')
            mst = list(tree.minimum_spanning_edges(
                G, algorithm="kruskal", data=False))
            all_edges = list(map(tuple, all_edge_index))
            mst_r = [t[::-1] for t in mst]
            nmst = list(set(all_edges) - set(mst) - set(mst_r))
            if len(nmst) < (len_val+len_test):
                raise ValueError(
                    "There are no enough edges to be removed for validation/testing. Please use a smaller prob_test or prob_val.")
        else:
            mst = []
            nmst = edge_index.T.tolist()

        rs = np.random.RandomState(seed)
        datasets = {}
        max_samples = int(ratio*len(edge_index.T))+1
        assert ratio <= 1.0 and ratio > 0, "ratio should be smaller than 1.0 and larger than 0"
        assert ratio > prob_val + prob_test, "ratio should be larger than prob_val + prob_test"
        for ind in range(splits):
            rs.shuffle(nmst)
            rs.shuffle(neg_edges)
            if task in ["direction", 'three_class_digraph']:
                ids_test = nmst[:len_test]+neg_edges[:len_test]
                ids_val = nmst[len_test:len_test+len_val] + \
                    neg_edges[len_test:len_test+len_val]
                if len_test+len_val < len(nmst):
                    ids_train = nmst[len_test+len_val:max_samples] + \
                        mst+neg_edges[len_test+len_val:max_samples]
                else:
                    ids_train = mst+neg_edges[len_test+len_val:max_samples]

                ids_test, labels_test, _, _ = undirected_label2directed_label(
                    A, ids_test, task, True)
                ids_val, labels_val, _, _ = undirected_label2directed_label(
                    A, ids_val, task, True)
                ids_train, labels_train, _, undirected_train = undirected_label2directed_label(
                    A, ids_train, task, True)
            elif task == "existence":
                ids_test = nmst[:len_test]+neg_edges[:len_test]
                ids_val = nmst[len_test:len_test+len_val] + \
                    neg_edges[len_test:len_test+len_val]
                if len_test+len_val < len(nmst):
                    ids_train = nmst[len_test+len_val:max_samples] + \
                        mst+neg_edges[len_test+len_val:max_samples]
                else:
                    ids_train = mst+neg_edges[len_test+len_val:max_samples]
                ids_test, labels_test, _, _ = undirected_label2directed_label(
                    A, ids_test, task, False)
                ids_val, labels_val, _, _ = undirected_label2directed_label(
                    A, ids_val, task, False)
                ids_train, labels_train, _, undirected_train = undirected_label2directed_label(
                    A, ids_train, task, False)
                weights = A[ids_val[:, 0], ids_val[:, 1]]
                assert abs(weights[:, labels_val == 1]).mean() == 0

            if task in ['direction']:
                ids_train = ids_train[labels_train < 2]
                labels_train = labels_train[labels_train < 2]
                ids_test = ids_test[labels_test < 2]
                labels_test = labels_test[labels_test < 2]
                ids_val = ids_val[labels_val < 2]
                labels_val = labels_val[labels_val < 2]
            observed_edges = -np.ones((len(ids_train), 2), dtype=np.int32)
            observed_weight = np.zeros((len(ids_train), 1), dtype=np.float32)
            direct = (
                np.abs(A[ids_train[:, 0], ids_train[:, 1]].data) > 0).flatten()
            observed_edges[direct, 0] = ids_train[direct, 0]
            observed_edges[direct, 1] = ids_train[direct, 1]
            observed_weight[direct, 0] = np.array(
                A[ids_train[direct, 0], ids_train[direct, 1]]).flatten()
            valid = (np.sum(observed_edges, axis=-1) >= 0)
            observed_edges = observed_edges[valid]
            observed_weight = observed_weight[valid]
            if len(undirected_train) > 0:
                undirected_train = np.array(undirected_train)
                observed_edges = np.vstack(
                    (observed_edges, undirected_train))
                observed_weight = np.vstack((observed_weight, np.array(A[undirected_train[:, 0],
                                                                    undirected_train[:, 1]]).flatten()[:, None]))

            assert(len(edge_index.T) >= len(observed_edges)), 'The original edge number is {} \
                while the observed graph has {} edges!'.format(len(edge_index.T), len(observed_edges))
            datasets[ind] = {}
            datasets[ind]['graph'] = torch.from_numpy(
                observed_edges.T).long()
            datasets[ind]['weights'] = torch.from_numpy(
                observed_weight.flatten()).float()
            datasets[ind]['train'] = {}
            datasets[ind]['train']['edges'] = torch.from_numpy(
                ids_train).long()
            datasets[ind]['train']['label'] = torch.from_numpy(
                labels_train).long()
            datasets[ind]['val'] = {}
            datasets[ind]['val']['edges'] = torch.from_numpy(
                ids_val).long()
            datasets[ind]['val']['label'] = torch.from_numpy(
                labels_val).long()
            datasets[ind]['test'] = {}
            datasets[ind]['test']['edges'] = torch.from_numpy(
                ids_test).long()
            datasets[ind]['test']['label'] = torch.from_numpy(
                labels_test).long()
        np.save(cache_edge_split, datasets)
        observed_edge_idx = datasets[edge_split_id]['graph']
        observed_edge_weight = datasets[edge_split_id]['weights']
        train_edge_pairs_idx = datasets[edge_split_id]['train']['edges']
        val_edge_pairs_idx = datasets[edge_split_id]['val']['edges']
        test_edge_pairs_idx = datasets[edge_split_id]['test']['edges']
        train_edge_pairs_label = datasets[edge_split_id]['train']['label']
        val_edge_pairs_label = datasets[edge_split_id]['val']['label']
        test_edge_pairs_label = datasets[edge_split_id]['test']['label']
    return observed_edge_idx, observed_edge_weight, train_edge_pairs_idx, val_edge_pairs_idx, test_edge_pairs_idx, train_edge_pairs_label, val_edge_pairs_label, test_edge_pairs_label




def sample_per_class(random_state, labels, num_examples_per_class,
                     forbidden_indices=None, force_indices=None):
    num_samples = labels.shape[0]
    num_classes = labels.max()+1
    sample_indices_per_class = {index: [] for index in range(num_classes)}
    for class_index in range(num_classes):
        for sample_index in range(num_samples):
            if labels[sample_index] == class_index:
                if ((forbidden_indices is None or sample_index not in forbidden_indices)
                        and (force_indices is None or sample_index in force_indices)):
                    sample_indices_per_class[class_index].append(sample_index)
    if isinstance(num_examples_per_class, int):
        return np.concatenate(
            [random_state.choice(sample_indices_per_class[class_index], num_examples_per_class, replace=False)
             for class_index in range(num_classes)
             ])
    elif isinstance(num_examples_per_class, float):
        selection = []
        if force_indices is None:
            values, counts = np.unique(labels, return_counts=True)
        else:
            values, counts = np.unique(
                labels[force_indices], return_counts=True)
        for class_index, count in zip(values, counts):
            size = int(num_examples_per_class*count)
            selection.extend(random_state.choice(
                sample_indices_per_class[class_index], size, replace=False))
        return selection
    else:
        raise TypeError(
            "Please input a float or int number for the parameter num_examples_per_class.")

def get_train_val_test_seed_split(random_state,
                                  labels,
                                  train_size_per_class=None, val_size_per_class=None,
                                  test_size_per_class=None, seed_size_per_class=None,
                                  train_size=None, val_size=None,
                                  test_size=None, seed_size=None):
    num_samples = labels.shape[0]
    remaining_indices = list(range(num_samples))

    if train_size is None and train_size_per_class is None:
        raise ValueError(
            'Please input the values of train_size or train_size_per_class!')
    if seed_size is not None and seed_size_per_class is not None:
        raise Warning(
            'The seed_size_per_class will be considered if both seed_size and seed_size_per_class are given!')
    if test_size is not None and test_size_per_class is not None:
        raise Warning(
            'The test_size_per_class will be considered if both test_size and test_size_per_class are given!')
    if val_size is not None and val_size_per_class is not None:
        raise Warning(
            'The val_size_per_class will be considered if both val_size and val_size_per_class are given!')
    if train_size is not None and train_size_per_class is not None:
        raise Warning(
            'The train_size_per_class will be considered if both train_size and val_size_per_class are given!')

    if train_size_per_class is not None:
        train_indices = sample_per_class(
            random_state, labels, train_size_per_class)
    else:
        if isinstance(train_size, int):
            train_indices = random_state.choice(
                remaining_indices, train_size, replace=False)
        elif isinstance(train_size, float):
            train_indices = random_state.choice(remaining_indices, int(
                train_size*len(remaining_indices)), replace=False)
        else:
            raise TypeError(
                "Please input a float or int number for the parameter train_size.")

    if seed_size_per_class is not None:
        seed_indices = sample_per_class(
            random_state, labels, seed_size_per_class, force_indices=train_indices)
    elif seed_size is not None:
        if isinstance(seed_size, int):
            seed_indices = random_state.choice(
                train_indices, seed_size, replace=False)
        elif isinstance(seed_size, float):
            seed_indices = random_state.choice(train_indices, int(
                seed_size*len(train_indices)), replace=False)
        else:
            raise TypeError(
                "Please input a float or int number for the parameter seed_size.")
    else:
        seed_indices = []

    val_indices = []
    if val_size_per_class is not None:
        val_indices = sample_per_class(
            random_state, labels, val_size_per_class, forbidden_indices=train_indices)
        forbidden_indices = np.concatenate((train_indices, val_indices))
    elif val_size is not None:
        remaining_indices = np.setdiff1d(remaining_indices, train_indices)
        if isinstance(val_size, int):
            val_indices = random_state.choice(
                remaining_indices, val_size, replace=False)
        elif isinstance(val_size, float):
            val_indices = random_state.choice(remaining_indices, int(
                val_size*len(remaining_indices)), replace=False)
        else:
            raise TypeError(
                "Please input a float or int number for the parameter val_size.")
        forbidden_indices = np.concatenate((train_indices, val_indices))
    else:
        forbidden_indices = train_indices

    if test_size_per_class is not None:
        test_indices = sample_per_class(random_state, labels, test_size_per_class,
                                        forbidden_indices=forbidden_indices)
    elif test_size is not None:
        remaining_indices = np.setdiff1d(remaining_indices, forbidden_indices)
        if isinstance(test_size, int):
            test_indices = random_state.choice(
                remaining_indices, test_size, replace=False)
        elif isinstance(test_size, float):
            test_indices = random_state.choice(remaining_indices, int(
                test_size*len(remaining_indices)), replace=False)
        else:
            raise TypeError(
                "Please input a float or int number for the parameter test_size.")
    else:
        test_indices = np.setdiff1d(remaining_indices, forbidden_indices)

    assert len(set(train_indices)) == len(train_indices)
    assert len(set(val_indices)) == len(val_indices)
    assert len(set(test_indices)) == len(test_indices)
    assert len(set(seed_indices)) == len(seed_indices)
    assert len(set(train_indices) - set(val_indices)
               ) == len(set(train_indices))
    assert len(set(train_indices) - set(test_indices)
               ) == len(set(train_indices))
    assert len(set(val_indices) - set(test_indices)) == len(set(val_indices))
    if test_size is None and test_size_per_class is None:
        assert len(np.concatenate(
            (train_indices, val_indices, test_indices))) == num_samples

    if train_size_per_class is not None:
        train_labels = labels[train_indices]
        train_sum = np.sum(train_labels, axis=0)
        assert np.unique(train_sum).size == 1

    if val_size_per_class is not None:
        val_labels = labels[val_indices]
        val_sum = np.sum(val_labels, axis=0)
        assert np.unique(val_sum).size == 1

    if test_size_per_class is not None:
        test_labels = labels[test_indices]
        test_sum = np.sum(test_labels, axis=0)
        assert np.unique(test_sum).size == 1

    return train_indices, val_indices, test_indices, seed_indices

def node_class_split(name, data, split, cache_node_split, official_split, node_split_id,
                    train_size=None, val_size=None, test_size=None, 
                    train_size_per_class=None, val_size_per_class=None, test_size_per_class=None,
                    seed_size=None, seed_size_per_class=None, seed=[], 
                    data_split=10):
    
    if split == "official":
        have_split = ['wikics']
        if name in have_split:
            if name == 'wikics':
                with open(official_split, 'r') as f:
                    ori_data = json.load(f)
                train_masks = torch.tensor(ori_data['train_masks'], dtype=torch.bool)
                train_mask = train_masks[node_split_id]
                train_idx_list = torch.where(train_mask)[0]
                val_masks = torch.tensor(ori_data['val_masks'], dtype=torch.bool)
                val_mask = val_masks[node_split_id]
                val_idx_list = torch.where(val_mask)[0]
                test_mask = torch.tensor(ori_data['test_mask'], dtype=torch.bool)
                test_idx_list = torch.where(test_mask)[0]
                stopping_masks = torch.tensor(ori_data['stopping_masks'], dtype=torch.bool)
                stopping_mask = stopping_masks[node_split_id]
                stopping_idx_list = torch.where(stopping_mask)[0]
                return train_idx_list, val_idx_list, test_idx_list, None, stopping_idx_list
            
        else:
            try:
                cache_node_split_npy = cache_node_split + ".npy"
                split_full = np.load(cache_node_split_npy, allow_pickle=True)
                masks = dict(enumerate(split_full.flatten(), 1))[1]
            except:
                print("Execute node split, it may take a while")
                if train_size is None and train_size_per_class is None:
                    raise ValueError(
                        'Please input the values of train_size or train_size_per_class!')

                if seed_size is not None and seed_size_per_class is not None:
                    raise Warning(
                        'The seed_size_per_class will be considered if both seed_size and seed_size_per_class are given!')
                
                if test_size is not None and test_size_per_class is not None:
                    raise Warning(
                        'The test_size_per_class will be considered if both test_size and test_size_per_class are given!')
                
                if val_size is not None and val_size_per_class is not None:
                    raise Warning(
                        'The val_size_per_class will be considered if both val_size and val_size_per_class are given!')
                
                if train_size is not None and train_size_per_class is not None:
                    raise Warning(
                        'The train_size_per_class will be considered if both train_size and val_size_per_class are given!')

                if len(seed) == 0:
                    seed = list(range(data_split))
                if len(seed) != data_split:
                    raise ValueError(
                        'Please input the random seed list with the same length of {}!'.format(data_split))

                if isinstance(data.labels, torch.Tensor):
                    labels = data.labels.numpy()
                else:
                    labels = np.array(data.y)
                masks = {}
                masks['train'], masks['val'], masks['test'], masks['seed'] = [], [], [], []
                for i in range(data_split):
                    random_state = np.random.RandomState(seed[i])
                    train_indices, val_indices, test_indices, seed_indices = get_train_val_test_seed_split(random_state,
                                                                                                        labels, train_size_per_class, val_size_per_class, test_size_per_class, seed_size_per_class,
                                                                                                        train_size, val_size, test_size, seed_size)

                    train_mask = np.zeros((labels.shape[0], 1), dtype=int)
                    train_mask[train_indices, 0] = 1
                    val_mask = np.zeros((labels.shape[0], 1), dtype=int)
                    val_mask[val_indices, 0] = 1
                    test_mask = np.zeros((labels.shape[0], 1), dtype=int)
                    test_mask[test_indices, 0] = 1
                    seed_mask = np.zeros((labels.shape[0], 1), dtype=int)
                    if len(seed_indices) > 0:
                        seed_mask[seed_indices, 0] = 1

                    mask = {}
                    mask['train'] = torch.from_numpy(train_mask).bool()
                    mask['val'] = torch.from_numpy(val_mask).bool()
                    mask['test'] = torch.from_numpy(test_mask).bool()
                    mask['seed'] = torch.from_numpy(seed_mask).bool()
                    masks['train'].append(mask['train'])
                    masks['val'].append(mask['val'])
                    masks['test'].append(mask['test'])
                    masks['seed'].append(mask['seed'])
                np.save(cache_node_split, masks)
            train_masks = masks['train']
            val_masks = masks['val']
            test_masks = masks['test']
            seed_masks = masks['seed']
            train_mask = train_masks[node_split_id]
            val_mask = val_masks[node_split_id]
            test_mask = test_masks[node_split_id]
            seed_mask = seed_masks[node_split_id]
            train_idx_list = torch.where(train_mask)[0]
            val_idx_list = torch.where(val_mask)[0]
            test_idx_list = torch.where(test_mask)[0]
            seed_idx_list = torch.where(seed_mask)[0]
            return train_idx_list, val_idx_list, test_idx_list, seed_idx_list, None