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

from task.dig.LinkPredict import LinkPredict
from dataset.utils.load_data import get_citation_dataset



if __name__ == "__main__": 

    current_dir = os.path.dirname(os.path.abspath(__file__))    # 获取当前Python脚本的绝对路径中的目录部分（也就是example.py所在目录/home/ai/jyhan/benchmark/OpenPygDirected）
    config = BaseConfig(root_dir=current_dir)
    conf_file_name = "linkPredict_config_example.py" 
    conf_file_relative_path = os.path.join("config","dig","linkPredict", conf_file_name)  # 即/home/ai/jyhan/benchmark/OpenPygDirected/config/nodeCls/config_example.py
    print(conf_file_relative_path)
    config.load_config_file(conf_file_relative_path)    # 加载config_example文件   
    
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--mode', default=0 , type= int, help='the train mode')
    parser.add_argument('--dataset', help='unsigned & directed & unweighted data name', type=str, default="citeseerdir")
    # parser.add_argument('--root', help='unsigned & directed & unweighted data root', type=str, default="./datasets/directed/unweighted/")
    parser.add_argument('--node_split', help='unsigned & directed & unweighted data node split method', type=str, default="official")
    parser.add_argument('--edge_split', help='unsigned & directed & unweighted data edge split method', type=str, default="three_class_digraph")   # existence & direction & three_class_digraph
    parser.add_argument('--node_split_id', help='unsigned & directed & unweighted data node split id', type=int, default=0)
    parser.add_argument('--edge_split_id', help='unsigned & directed & unweighted data edge split id', type=int, default=0)
    parser.add_argument('--k', help='generate node features based on the structure topology', type=int, default=100)
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--recache', action="store_true", help="clean up the old adj data", default=True)
    parser.add_argument('--normalize-features', action="store_true", default=True)
    parser.add_argument('--adj-type', type=str, default='appr')
    args = parser.parse_args()

    #日志部分（用于训练开始时打印任务名称、数据集名称、模型名称
    now_time = datetime.datetime.now()
    log_dir = osp.join("logger", "linkPredict", config["model_param"]["model"], args.dataset)
    logger_name = osp.join(log_dir, str(now_time.strftime('%Y-%m-%d %H-%M-%S')) + ".log")
    logger = Logger(logger_name)
    logger.info("task: linkPredict")
    logger.info(f"dataset_name: {args.dataset}")
    logger.info(f'model_name: {config["model_param"]["model"]}')
    #提前加载数据集，将数据集与任务加载分开
    dataset_path = osp.join(osp.dirname(osp.realpath(__file__)),'dataset')  # 这段代码的作用是构造一个路径，指向当前脚本所在目录下的 dataset 文件夹，osp.realpath(__file__): 获取当前脚本文件的绝对路径
    dataset = load_directed_graph(logger=logger, args=args, name=args.dataset, root=dataset_path, k=args.k, node_split=args.node_split, node_split_id=args.node_split_id, edge_split=args.edge_split, edge_split_id=args.edge_split_id)
    # dataset = get_citation_dataset(args.dataset, args.alpha, args.recache, args.normalize_features, args.adj_type)
    
    # 将数据集假造好后分给到任务中去
    task = LinkPredict(logger, dataset, config)

    # 调用模型的 preprocess 方法，确保邻接矩阵和特征被正确预处理
    if config["model_param"]["model"] == "dhypr":
        task.model.preprocess(dataset.adj, dataset.features)

    if args.mode == 1:
        task.runs_norm()
    elif args.mode == 0:
        task.run()