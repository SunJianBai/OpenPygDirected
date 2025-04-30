
config_dict = {
    "task_param":{
        "seeds": [0, 1, 2],
        "launch_mode": 1,  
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
        "hidden_dim":  6,
        "num_layers": 3,        
        "dropout":0,
        "conv_type": "dir-gcn",
        "jk": "max",
        "normalize": False,
        "alpha": 0.5,
        "learn_alpha": False
    },
    "data_param":{
        "num_nodes_per_block_mean": 60, 
        "prob_in_mean":  0.15, 
        "prob_next_mean":  0.10, 
        "prob_out_mean": 0.05,
        "dataset_repreprocess_flag":False,
        "dataset_name":"DASBM_GraphCls",
        "dataset_path":" "

    }
}