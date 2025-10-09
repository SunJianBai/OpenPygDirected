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

from task.dig.SemiNodeCls import SemiNodeCls

if __name__ == "__main__": 

    current_dir = os.path.dirname(os.path.abspath(__file__))    # 获取当前Python脚本的绝对路径中的目录部分（也就是example.py所在目录/home/ai/jyhan/benchmark/OpenPygDirected）
    config = BaseConfig(root_dir=current_dir)
    conf_file_name = "config_example.py" 
    conf_file_relative_path = os.path.join("config","dig","nodeCls", conf_file_name)  # 即/home/ai/jyhan/benchmark/OpenPygDirected/config/nodeCls/config_example.py
    config.load_config_file(conf_file_relative_path)    # 加载config_example文件   
    
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--mode', default=0 , type= int, help='the train mode')
    parser.add_argument('--dataset', type=str, default="cornell", help='dataset name (default:cora)')#需要读入的数据库在这里改
    #parser.add_argument('--model_name', type=str, default="gcn", help='dataset name (default:cora)')

    args = parser.parse_args()
  
    #日志部分
    now_time = datetime.datetime.now()
    log_dir = osp.join("logger", "nodeclassification",config["model_param"]["model"], args.dataset)
    logger_name = osp.join(log_dir, str(now_time.strftime('%Y-%m-%d %H-%M-%S')) + ".log")
    logger = Logger(logger_name)
    logger.info("task: nodeclassification")
    logger.info(f"dataset_name: {args.dataset}")
    logger.info(f'model_name: {config["model_param"]["model"]}')
    logger.info(f"Training started with model: {config['model_param']['model']} on dataset: {args.dataset}")
    #提前加载数据集，将数据集与任务加载分开
    dataset_path = osp.join(osp.dirname(osp.realpath(__file__)),'dataset')
    dataset = load_directed_graph(logger, args, args.dataset, dataset_path ,args.dataset, args.dataset, args.dataset, args.dataset, args.dataset)
    logger.info(f"Dataset features shape: {dataset.features.shape}")
    logger.info(f"Dataset adjacency matrix shape: {dataset.adj.shape}")
    logger.info(f"Number of classes: {dataset.nb_classes}")
    logger.info(f"Train/Valid/Test split sizes: {len(dataset.train_index)}, {len(dataset.valid_index)}, {len(dataset.test_index)}")
    # 将数据集假造好后分给到任务中去
    task = SemiNodeCls(logger, dataset, config)
    if args.mode == 1:
        task.runs_norm()
    elif args.mode == 0:
        task.run()
