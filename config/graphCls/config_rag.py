import os.path as osp
import os
import torch
import numpy as np

config_dict = {
    "task_param":{
        "seeds": [0, 1, 2],
        "launch_mode": 1, # 0: single run, 1: multiple runs, 2: tune   
        "lr": 0.002,
        "weight_decay": 1e-6,
        "epochs": 30,
        "device": "cuda:0",
        "batch_size":128,

        "task_preprocess_flag": False,

    },
    "model_param":{
        "model": 'dagnn',
        "hs": 501,
        "nz": 56,
    },
    "data_param":{
        
    }
}