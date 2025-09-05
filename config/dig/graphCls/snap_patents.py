import sys
import os
import scipy
import numpy as np
import torch
import os.path as osp
import scipy.sparse as sp
import pickle as pkl

# **获取当前脚本的路径**
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(project_root)

from data.base_data import DirGraph
from data.utils import remove_self_loops
from dataset.utils.utils import even_quantile_labels

# **加载数据**
dataset_dir = "dataset/snap_patents/raw"
mat_file = osp.join(dataset_dir, 'snap_patents.mat')
fulldata = scipy.io.loadmat(mat_file)

# **打印数据**
print("原始数据列表：")
for key, value in fulldata.items():
    if key.startswith("__"):
        continue
    print(f"{key}: {value.shape}, dtype={value.dtype}")

# **加载节点和边信息**
edge_index = torch.tensor(fulldata['edge_index'], dtype=torch.long)
features = torch.tensor(fulldata['node_feat'].todense(), dtype=torch.float)
nb_nodes = int(fulldata['num_nodes'].squeeze())  # ✅ 确保 nb_nodes 是整数
nb_classes = 5

# **转换 row, col, edge_weight**
row = edge_index[0].cpu().numpy().astype(np.int64)
col = edge_index[1].cpu().numpy().astype(np.int64)
edge_weight = np.ones_like(row, dtype=np.float32)  # ✅ 确保 `edge_weight` 长度和 row/col 相同，且是 float32

# **检查 row, col, edge_weight 长度**
print(f"row: {len(row)}, col: {len(col)}, edge_weight: {len(edge_weight)}")

# **创建稀疏矩阵**
adj = sp.csc_matrix((edge_weight, (row, col)), shape=(nb_nodes, nb_nodes))

# **处理 labels**
years = fulldata['years'].flatten()
labels = even_quantile_labels(years, nb_classes, verbose=False)
labels = torch.tensor(labels, dtype=torch.long)

# **修正 onehot_labels**
onehot_labels = torch.zeros(nb_nodes, nb_classes).scatter_(1, labels.view(-1, 1), 1)

# **构造 DirGraph 对象**
g = DirGraph(row, col, edge_weight, edge_index, nb_nodes, nb_classes, features, labels, onehot_labels, adj)

# **保存数据**
output_path = "dataset/snap_patents/processed/snap_patents.dirgraph"
with open(output_path, 'wb') as rf:
    try:
        pkl.dump(g, rf)
        print(f"✅ 成功保存数据到 {output_path}")
    except IOError as e:
        print(f"❌ 保存失败: {e}")
        exit(1)
