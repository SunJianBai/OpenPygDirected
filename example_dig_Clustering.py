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

from task.dig.GraphClustering import GraphClustering


# 图聚类任务
if __name__ == "__main__": 

    current_dir = os.path.dirname(os.path.abspath(__file__))    # 获取当前Python脚本的绝对路径中的目录部分（也就是example.py所在目录/home/ai/jyhan/benchmark/OpenPygDirected）
    config = BaseConfig(root_dir=current_dir)
    conf_file_name = "config_digrac_Clustering.py" 
    conf_file_relative_path = os.path.join("config","dig","graphClustering", conf_file_name)  # 即/home/ai/jyhan/benchmark/OpenPygDirected/config/clusteringCls/config_example_digrac.py
    config.load_config_file(conf_file_relative_path)    # 加载config_example文件   
    
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--mode', default=0 , type= int, help='the train mode')
    parser.add_argument('--dataset', type=str, default=config["data_param"]["data_name"], help='dataset name (default:cora)')#需要读入的数据库在这里改

    args = parser.parse_args()

    #日志部分
    now_time = datetime.datetime.now()
    log_dir = osp.join("logger", "GraphClustering",config["model_param"]["model"], args.dataset)
    logger_name = osp.join(log_dir, str(now_time.strftime('%Y-%m-%d %H-%M-%S')) + ".log")
    logger = Logger(logger_name)
    logger.info("task: GraphClustering")
    logger.info(f"dataset_name: {args.dataset}")
    logger.info(f'model_name: {config["model_param"]["model"]}')
    #提前加载数据集，将数据集与任务加载分开
    dataset_path = osp.join(osp.dirname(osp.realpath(__file__)),'dataset')
    dataset = load_directed_graph(logger, args, args.dataset, dataset_path ,args.dataset, args.dataset, args.dataset, args.dataset, args.dataset)
    print("Features shape:", dataset.features.shape)
    print("Edge index shape:", dataset.edge_index.shape)
    print("Labels shape:", dataset.labels.shape)
    task = GraphClustering(logger, dataset, config)
    if args.mode == 1:
        task.runs_norm()
    elif args.mode == 0:
        task.run()