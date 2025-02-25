import os
from hyperopt import hp
import os.path as osp
import os

dataset_name = "MalNetTiny"
dataset_path = osp.join(osp.dirname(osp.realpath(__file__)), '..', '..', 'dataset', dataset_name, "data")
# 数据集文件是存储在对应的dataset/dataset_name/data文件夹下的raw和processed中
model_preprocess_root_dir = os.path.join(dataset_path, "modelPreprocess")
# 实验次数
num_samples = 4

hidden_dim = hp.choice("hidden_dim", [8,16])

config_dict = {
    "task_param":{
        # "seeds": [0, 1, 2],
        "seed": 0,
        "num_samples": num_samples,
        "launch_mode": 2, # 0: single run, 1: multiple runs, 2: tune   
        "task_input_dim": 2,
        "task_output_dim": 5,     
        "lr": 0.002,
        "weight_decay": 1e-6,
        "epochs": 3,
        "device": "cuda",
        "batch_size":2,

        "task_preprocess_flag": False          
    },
    "model_param":{
        "model_preprocess_flag": False,
        "model_repreprocess_flag":False,
        "model": "dirgnn",
        "model_input_dim":2,
        "model_output_dim": 5,
        "hidden_dim":  hidden_dim,
        "num_layers": 3,        
        "dropout":0,
        "conv_type": "dir-gcn",
        "jk": "max",
        "normalize": False,
        "alpha": 0.5,
        "learn_alpha": False
    },
    "data_param":{
        "dataset_repreprocess_flag":False,
        "dataset_name":dataset_name,
        "dataset_path": dataset_path,
        "model_preprocess_root_dir" : model_preprocess_root_dir
    }
}