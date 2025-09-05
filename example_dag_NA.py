import datetime
import sys

from dataset.utils.load_dig_dag_data import load_dig_dag_graph
from dataset.utils.load_data import load_directed_graph
from logger import Logger
# sys.path.append("../../")
import os
import os.path as osp
# import OpenPygDirected 
from  config.Config import BaseConfig
import argparse
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.utils import add_order_info
from task.dag.NA import NA
from task.dig.SemiNodeCls import SemiNodeCls

if __name__ == "__main__": 

    current_dir = os.path.dirname(os.path.abspath(__file__))    # 获取当前Python脚本的绝对路径中的目录部分（也就是example.py所在目录/home/ai/jyhan/benchmark/OpenPygDirected）
    config = BaseConfig(root_dir=current_dir)
    conf_file_name = "config_dvae_NA.py" 
    conf_file_relative_path = os.path.join("config","dag","NA", conf_file_name)  # 即/home/ai/jyhan/benchmark/OpenPygDirected/config/nodeCls/config_example.py
    config.load_config_file(conf_file_relative_path)    # 加载config_example文件   
    
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--mode', default=0 , type= int, help='the train mode')
    parser.add_argument('--dataset', type=str, default="NA_6", help='dataset name (default:cora)')#需要读入的数据库在这里改
    #parser.add_argument('--model_name', type=str, default="gcn", help='dataset name (default:cora)')

    args = parser.parse_args()
    args.dataset = config["data_param"]["data_name"]

    #日志部分
    now_time = datetime.datetime.now()
    #log_dir = osp.join("logger", "na",config["model_param"]["model"], args.dataset)
    log_dir = osp.join("logger", "na", config["model_param"]["model"], config["data_param"]["data_name"])
    logger_name = osp.join(log_dir, str(now_time.strftime('%Y-%m-%d %H-%M-%S')) + ".log")
    logger = Logger(logger_name)
    logger.info("task: na")
    logger.info(f"dataset_name: {args.dataset}")
    logger.info(f'model_name: {config["model_param"]["model"]}')
    #提前加载数据集，将数据集与任务加载分开
    dataset_path = osp.join(osp.dirname(osp.realpath(__file__)),'dataset')
    dataset = load_dig_dag_graph(logger, args.dataset, dataset_path)
    task = NA(logger, dataset, config)
    if args.mode == 1:
        task.runs_norm()
    elif args.mode == 0:
        task.run()
        