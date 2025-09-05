import datetime
import sys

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

from dataset.utils.load_dig_dag_data import load_dig_dag_graph

from task.dag.LinkPredict import LinkPredict
from task.utils.dag_LinkPredict.constants import *
from ogb.graphproppred import Evaluator, PygGraphPropPredDataset

if __name__ == "__main__": 

    current_dir = os.path.dirname(os.path.abspath(__file__))    # 获取当前Python脚本的绝对路径中的目录部分（也就是example.py所在目录/home/ai/jyhan/benchmark/OpenPygDirected）
    config = BaseConfig(root_dir=current_dir)
    conf_file_name = "config_dagnn_LP.py" 
    conf_file_relative_path = os.path.join("config","dag","LP", conf_file_name)  # 即/home/ai/jyhan/benchmark/OpenPygDirected/config/dag/config_dagnn_LP.py
    config.load_config_file(conf_file_relative_path)    # 加载config_example文件   

    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--mode', default=0 , type= int, help='the train mode')
    parser.add_argument('--dataset', type=str, default="NA_6", help='dataset name (default:cora)')#需要读入的数据库在这里改
    #parser.add_argument('--model_name', type=str, default="gcn", help='dataset name (default:cora)')
    parser.add_argument('--root', default=None , type= int, help='the root file path')

    args = parser.parse_args()
    args.dataset = config["data_param"]["dataset"]
    args.root = config["task_param"]["dir_data"]

    
    #日志部分
    now_time = datetime.datetime.now()
    #log_dir = osp.join("logger", "na",config["model_param"]["model"], args.dataset)
    log_dir = osp.join("logger", "LinkPredict", config["task_param"]["gnn"], config["data_param"]["dataset"])
    logger_name = osp.join(log_dir, str(now_time.strftime('%Y-%m-%d %H-%M-%S')) + ".log")
    logger = Logger(logger_name)
    logger.info("task: LinkPredict")
    logger.info(f'dataset_name: {config["data_param"]["dataset"]}')
    logger.info(f'model_name: {config["task_param"]["gnn"]}')

    #提前加载数据集，将数据集与任务加载分开
    dataset = load_dig_dag_graph(logger, args.dataset, args.root)    # root即/home/ai/jyhan/benchmark/OpenPygDirected/dataset/ogbg-code/data"
    dataset.eval_metric = "acc"
    dataset.task_type = "classification"
    
    # 将数据集假造好后分给到任务中去
    task = LinkPredict(logger, dataset, config)
    if args.mode == 1:
        task.runs_norm()
    elif args.mode == 0:
        task.run()