import os.path as osp
import os
import torch
import numpy as np

config_dict = {
    "task_param": {
        "optimizer": "Adam",  # 优化器 Adam 或 SGD
        "supervised": False,  # 是否使用有监督学习
        "seeds": [0, 1, 2],
        "launch_mode": 1,  # 0: single run, 1: multiple runs, 2: tune
        "lr": 1e-4,  # 降低学习率以防止nan
        "weight_decay": 1e-6,
        "epochs": 30,
        "pretrain_epochs": 30,  # 预训练轮数
        "device": "cuda:0",  # 如果没有GPU，可以改为 "cpu"
        "batch_size": 32,
        "imbalance_coeff": 0.5,
        "ce_coeff": 0.5,
        "task_preprocess_flag": False,
        'num_trials': 2,  # 试验次数
        "imbalance_coeff": 0.5,  # 不平衡系数
        "report_normalizations": "plain",     #'vol_sum','vol_min','vol_max','plain'
        "report_thresholds": 'std',   #'sort', 'std', 'naive'
        "early_stopping": 10,  # 早停轮数
        "AllTrain" : False,  # 是否使用全量训练
    },
    "model_param": {
        "model": "digrac",
        
        "model_preprocess_flag": False,  # 如果需要额外预处理，可以设置为True
        "model_repreprocess_flag": False,
        "model_input_dim": 1,  # 节点特征维度，保持为1，或者根据数据集修改
        'model_output_dim': 5,  # 设置为聚类的簇数
        "hidden_dim": 32,
        "num_layers": 2,
        
        "dropout": 0,
        'hop': 2,
        'tau': 0.5,
        'num_clusters': 10,  # 目标簇数（聚类）
        'nfeat': 1,  # 节点特征维度（此值可以根据数据集的特征数量进行调整）
        'temperature': 1,  # Softmax温度参数
    },
    "data_param": {
        'data_name': 'migration',  # 数据集名称，根据需要调整
    }
}
