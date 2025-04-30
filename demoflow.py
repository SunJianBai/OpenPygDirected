import datetime
import sys

from dataset.utils.load_data import load_directed_graph
from logger import Logger
# sys.path.append("../../")
import os
# import OpenPygDirected 
from  task.GraphCls import GraphCls
from  config.Config import BaseConfig

import json
import ray
from ray import train, tune
from ray.train import Checkpoint, RunConfig
from ray.tune.schedulers import ASHAScheduler
from ray.tune.search.hyperopt import HyperOptSearch
from ray.tune import CLIReporter
from hyperopt import hp
from ray.air.integrations.wandb import WandbLoggerCallback

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


if __name__ == "__main__":
    # 假设你已有相应的 DASBMConfig，或直接用 BaseConfig
    # 获取当前文件所在的路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    config = BaseConfig(root_dir=current_dir)
    conf_file_name = "config_Cora_runs_graphcls.py" # 注意这里！directeddata.py中process函数的数据集处理过程里用到的self.name就是这个配置文件里面的dataset_name
    # "config_DASBM_runs_graphcls.py", "config_MalNetTiny_runs_graphcls.py", "config_MalNetTiny_tune_graphcls.py"
    conf_file_relative_path = os.path.join("config","graphCls", conf_file_name)
    config.load_config_file(conf_file_relative_path)    
    
    data_config =config["data_param"]
    #日志部分
    now_time = datetime.datetime.now()
    log_dir = os.path.join("logger", "graphCls",config["model_param"]["model"], data_config["dataset_name"])
    logger_name = os.path.join(log_dir, str(now_time.strftime('%Y-%m-%d %H-%M-%S')) + ".log")
    logger = Logger(logger_name)
    logger.info("task: GraphCls")
    logger.info(f"dataset_name: {data_config['dataset_name']}")
    logger.info(f"model_name: {config['model_param']['model']}")
    #提前加载数据集，将数据集与任务加载分开
    dataset = load_directed_graph(logger, data_config, data_config["dataset_name"], data_config["dataset_path"], data_config["dataset_name"], data_config["dataset_name"], data_config["dataset_name"], data_config["dataset_name"], data_config["dataset_name"])

    # task = GraphCls(config)
    task = GraphCls(logger, dataset, config)
    if config.task_param["launch_mode"] == 1:
        task.runs_norm()
    elif config.task_param["launch_mode"] == 0:
        task.run()
        
