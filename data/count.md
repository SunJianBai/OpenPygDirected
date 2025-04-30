# am_computer
adj_data: (287209,), dtype=float32
adj_indices: (287209,), dtype=int32
adj_indptr: (13753,), dtype=int32
adj_shape: (2,), dtype=int64
attr_data: (3675081,), dtype=float32
attr_indices: (3675081,), dtype=int32
attr_indptr: (13753,), dtype=int32
attr_shape: (2,), dtype=int64
labels: (13752,), dtype=int64
class_names: (10,), dtype=<U19

# am_photo
adj_data: (143663,), dtype=float32
adj_indices: (143663,), dtype=int32
adj_indptr: (7651,), dtype=int32
adj_shape: (2,), dtype=int64
attr_data: (1979909,), dtype=float32
attr_indices: (1979909,), dtype=int32
attr_indptr: (7651,), dtype=int32
attr_shape: (2,), dtype=int64
labels: (7650,), dtype=int64
class_names: (8,), dtype=<U19

# migration
indices: (721432,), dtype=int32
indptr: (3076,), dtype=int32
format: (), dtype=|S3
shape: (2,), dtype=int64
data: (721432,), dtype=float64

# cora_full 
adj_data: (65311,), dtype=float32
adj_indices: (65311,), dtype=int32
adj_indptr: (19794,), dtype=int32
adj_shape: (2,), dtype=int64
attr_data: (1125610,), dtype=float32
attr_indices: (1125610,), dtype=int32
attr_indptr: (19794,), dtype=int32
attr_shape: (2,), dtype=int64
labels: (19793,), dtype=int64
node_names: (19793,), dtype=<U8
attr_names: (8710,), dtype=<U19
class_names: (70,), dtype=<U63

# tolokers
node_features: (11758, 10), dtype=float32
node_labels: (11758,), dtype=int64
edges: (519000, 2), dtype=int64
train_masks: (10, 11758), dtype=bool
val_masks: (10, 11758), dtype=bool
test_masks: (10, 11758), dtype=bool

# pokec
https://drive.google.com/file/d/1dNs5E7BrWJbgcHeQ_zuy5Ozp2tRCWG0y/view
edge_index: (2, 30622564), dtype=int64
node_feat: (1632803, 65), dtype=int64
num_nodes: (1, 1), dtype=int64
label: (1, 1632803), dtype=int64

# ogbn_arxiv
edge.csv.gz: (1166243, 2), dtype=int64
num-node-list.csv.gz: (), dtype=int64
node-label.csv.gz: (169343,), dtype=int64
num-edge-list.csv.gz: (), dtype=int64
node-feat.csv.gz: (169343, 128), dtype=float64
node_year.csv.gz: (169343,), dtype=int64


# snap_patents
https://drive.google.com/file/d/1ldh23TSY1PwXia6dU0MYcpyEgX-w3Hia/view
edge_index: (2, 13975791), dtype=int64
node_feat: (2923922, 269), dtype=int8
num_nodes: (1, 1), dtype=int64
years: (1, 2923922), dtype=int64

# ogbn_papers100M
node_feat: (111059956, 128), dtype=float32
edge_index: (2, 1615685872), dtype=int64
num_nodes_list: (1,), dtype=int64
num_edges_list: (1,), dtype=int64
node_year: (111059956, 1), dtype=int64
node_label: (111059956, 1), dtype=float32