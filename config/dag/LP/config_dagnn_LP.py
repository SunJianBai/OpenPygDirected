import os.path as osp
import os
import torch
import numpy as np


config_dict = {
    "task_param":{
        "device": "cuda:0",
        "weight_decay": 1e-6,
        
        "gnn": 'dagnn',
        "drop_ratio": 0,
        "max_seq_len": 5,
        "num_vocab": 5000,
        "lr": 1e-3,            # 替换为实际值
        "num_layer": 5,      # 替换为实际值
        "emb_dim": 300,
        "batch_size": 8,  # 替换为实际值
        "folds": 5,         # 替换为实际值
        "epochs": 1000,       # 替换为实际值
        "num_workers": 8, # 替换为实际值
        "dir_data": "/home/ai/jyhan/benchmark/OpenPygDirected/dataset",      # 替换为实际值
        "dir_save": "/home/ai/jyhan/benchmark/OpenPygDirected/dataset/ogbg-code/saved_models",      # 替换为实际值
        "filename": "dagnn_ea1_l2_b1_aattn_h_pa0_pmax_c0.25_lr1e-3_train15",      # 替换为实际值
        "train_idx": "train15",     # 替换为实际值
        "clip": "0.25",          # 替换为实际值
        "checkpointing": 1,
        "checkpoint": "", # 替换为实际值
        "patience": 10,       # 替换为实际值
    },
    "model_param": {
        "n": 1,
        "m": 1,
        "numclass": 5,
        "dagnn_mapper_bias": 1, # 替换为实际值
        "dagnn_wea": 1,                  # 替换为实际值
        "dagnn_layers": 2,           # 替换为实际值
        "dagnn_bidir": 1,             # 替换为实际值
        "dagnn_agg": 'attn_h',                 # 替换为实际值
        "dagnn_out_pool_all": 0,   # 替换为实际值
        "dagnn_out_pool": 'max',           # 替换为实际值
        "dagnn_dropout": 0,         # 替换为实际值
    },
    "data_param": {
        "dataset": "ogbg-code2",
    }
}
