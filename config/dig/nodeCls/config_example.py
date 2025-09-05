import os.path as osp
import os
import torch
import numpy as np

config_dict = {
    "task_param":{
        "seeds": [0, 1, 2],
        "launch_mode": 1, # 0: single run, 1: multiple runs, 2: tune   
        "lr": 0.005,  # 学习率
        "weight_decay": 1e-6,
        "epochs": 32,  # 训练轮数
        "device": "cuda:0",
        "batch_size":128,

        "task_preprocess_flag": True,  # 任务预处理

    },
    "model_param":{
        "model_preprocess_flag": False,
        "model_repreprocess_flag":False,
        
        "model": "pace_vae",  # 在这改model名称 origin: dirgcn
        
        "model_input_dim":16,
        'model_output_dim':32,
        "hidden_dim":  8, 
        "num_layers": 2,        
        "dropout":0.5,  # 防止过拟合
        #dirgnn
        "jk": "max",
        "normalize": False,
        "alpha": 0.5,
        "learn_alpha": False,
        "conv_type":"dir-gcn",

        
        # DiGAE
        'beta' : 0.2,
        'self_loops': False,
        'adaptive': False,
        
        #A2DUG
        "num_nodes":195 ,#节点数
        "num_edge_layers":3, #边卷积层的数量
        "wo_agg": False, #是否禁用聚合模块（布尔值）
        "wo_mlp":False, # 是否禁用 MLP 模块
        "wo_undirected":True, # 是否禁用无向图处理
        "wo_directed": False, #是否禁用有向图处理
        "wo_adj": False,  # 是否禁用邻接矩阵相关模块
        "wo_transpose": False, # 是否禁用转置矩阵处理
        "num_agg_layers":2, # 聚合层数
        "num_node_layers": 3, # 节点卷积层数
        "final_layers":2, # 最终 MLP 层数
        
        
        # ADPA
        "adpa_r": 0.42742,
        "adpa_feat_dim": 1703,
        "adpa_hidden_dim": 32,
        "adpa_num_nodes": 183,
        "adpa_dropout": 0.64251,
        "adpa_prop_steps": 2,
        "adpa_num_layers": 1,
        "adpa_task_level": None,

        
        #MGC wisconsin
        "mgc_nn_type": "real",
        "mgc_model_input_dim": 1703,
        "mgc_hidden_dim": 10,
        "mgc_model_output_dim": 5,
        "mgc_num_layers": 2,
        "mgc_dropout": 0.5,
        "mgc_enable_bias": True,

        #fabernet arxiv-year
        'fabernet_lr': 0.005,
        'fabernet_hidden_dim': 256,
        'fabernet_num_layers': 6,
        'fabernet_jk': "cat",
        'fabernet_patience': 200,
        'fabernet_conv_type': "fabernet",
        'fabernet_weight_decay': 0.1,
        'fabernet_k_plus': 1,
        'fabernet_exponent': -0.25,
        'fabernet_lrelu_slope': 0,
        'fabernet_weight_penalty': 'exp',
        'zero_order':False,

        # lightdic
        'lightdic_data_name': 'cornell',
        'lightdic_prop_steps': 4,
        'lightdic_r': 0.5,
        'lightdic_q': 0.056,
        'lightdic_feat_dim': 1703,  # 3704
        'lightdic_edge_dim': 2,
        'lightdic_task_level': 'edge',

        # magnet
        "magent_num_filter" : 1 , # 卷积核数量
        "magent_K": 2,
        "magent_activation": True,
        'magnet_num_layers':2 ,
        'magnet_dropout':0.0, 
        
        'magnet_randomseed': -1,
        'magnet_data_path': '../dataset',
        'magnet_q':0,
        'magnet_K':2, 
        
        # dgcn
        "r": 0.5,


        # pace_vae
        "pace_vae_max_n":1000,
        "pace_vae_nvt":4,
        "pace_vae_ST":0,
        "pace_vae_ET":1,
        "pace_vae_SS":2

    },
    "data_param":{
        'data_name': 'citeseer'
    }
}