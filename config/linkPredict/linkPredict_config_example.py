import os.path as osp
import os
import torch
import numpy as np

config_dict = {
    "task_param":{
        "task_name": "LinkClassification",
        "normalize_times": 1,
        "early_stop": 200,
        "seeds": [0, 1, 2],
        "launch_mode": 0, # 0: single run, 1: multiple runs, 2: tune   
        "lr": 0.0005,
        "weight_decay": 1e-6,
        "epochs": 30,
        "device": "cuda:0",
        "batch_size":16,
        "task_preprocess_flag": False,
        
        "gpu_no":0,
        "runs":20,
        "c_lr": 0.01  # 为超曲率参数设置单独的学习率
    },
    "model_param":{
        "model_preprocess_flag": False,
        "model_repreprocess_flag":False,
        "model": "dhypr",  # 在这改model名称 origin: dirgcn
        "model_input_dim":16,
        'model_output_dim':torch.tensor(6),
        "hidden_dim": 64,  # 隐藏层维度
        "num_layers": 2,  # 层数
        "dropout":0,
        "jk": "max",
        "normalize": False,
        "alpha": 0.5,
        "learn_alpha": False,

        
        # DiGAE
        'beta' : 0.2,
        'self_loops': False,
        'adaptive': False,
        
        #一些是A2DUG的参数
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
        'ay_lr': 0.005,
        'ay_hidden_dim': 256,
        'ay_num_layers': 6,
        'ay_jk': "cat",
        'ay_patience': 200,
        'ay_conv_type': "fabernet",
        'ay_weight_decay': 0.1,
        'ay_k_plus': 1,
        'ay_exponent': -0.25,
        'ay_lrelu_slope': 0,
        'ay_weight_penalty': 'exp',

        # lightdic
        'lightdic_data_name': 'citeseerdir',
        'lightdic_prop_steps': 4,
        'lightdic_r': 0.5,
        'lightdic_q': 0.035,
        'lightdic_feat_dim': 3703,  # 3704
        'lightdic_edge_dim': 6,
        'lightdic_task_level': 'edge'

    },
    "data_param":{
        'data_name': 'cornell'
    }
}