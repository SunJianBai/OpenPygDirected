import argparse
import datetime
import os
import time
import warnings

import torch

from configs.data_config import add_data_config
from configs.model_config import add_model_config
from configs.training_config import add_training_config
from datasets.load_data import load_directed_graph
from logger import Logger
from models.model_init import ModelZoo
from tasks.SpCo_classification import SpCoClassification
from tasks.ccassg_classification import CCASSGClassification
from tasks.grace_classification import GRACEClassification
from tasks.lsrgnn_classification import LSRGNNNodeClassification
from tasks.node_classification import NodeClassification, OODNodeClassification
from tasks.sp2_classification import Sp2NodeClassification
from tasks.srgnnclassification import SRGNNNodeClassification
from tasks.unsupervised_node_classification import UnsupervisedNodeClassification
from tasks.canet_calssification import CaNetClassification
from utils import seed_everything, get_params

warnings.filterwarnings("ignore")

# try:
#     # 5678 is the default attach port in the VS Code debug configurations. Unless a host and port are specified, host defaults to 127.0.0.1
#     debugpy.listen(("localhost", 9505))
#     print("Waiting for debugger attach")
#     debugpy.wait_for_client()
# except Exception as e:
#     pass

if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    add_data_config(parser)
    add_model_config(parser)
    add_training_config(parser)
    args = parser.parse_args()

    dataset_name = args.data_name
    model_name = args.model_name

    now_time = datetime.datetime.now()

    log_dir = os.path.join("log", model_name, dataset_name, args.data_node_split)
    logger_name = os.path.join(log_dir, str(now_time.strftime('%Y-%m-%d %H-%M-%S')) + ".log")
    logger = Logger(logger_name)

    logger.info(f"program start: {now_time}")

    # set up seed
    logger.info(f"random seed: {args.seed}")
    seed_everything(args.seed)
    device = torch.device('cuda:{}'.format(args.gpu_id) if (args.use_cuda and torch.cuda.is_available()) else 'cpu')

    # set up datasets
    set_up_datasets_start_time = time.time()
    logger.info(f"Load unsigned & directed & unweighted network: {args.data_name}")
    dataset = load_directed_graph(logger, args, name=args.data_name, root=args.data_root, k=args.data_dimension_k,
                                  node_split=args.data_node_split, edge_split=args.data_edge_split,
                                  node_split_id=args.data_node_split_id, edge_split_id=args.data_edge_split_id)
    # print(dataset)
    #dataset.adj  scipy.sparse._csr.csr_matrix 2708*2708   
    #dataset.x tensor 2708*1791
    #sp.coo_matrix(dataset.adj),sp.coo_matrix(dataset.x)进行类型转换
    #adj=sp.coo_matrix(dataset.adj),features=sp.coo_matrix(dataset.x)
    set_up_datasets_end_time = time.time()
    
    if args.data_name in ("cora", "citeseer", "pubmed"):
        val_noise = torch.zeros_like(dataset.x)
        test_noise = torch.zeros_like(dataset.x)
        for idx in dataset.val_idx:
            val_noise[idx]+= torch.normal(dataset.y[idx].float(), 0.1)
            #val_noise[idx]+= torch.normal(torch.tensor(0).float(), 0.1)
        for idx in dataset.test_idx:
            test_noise[idx]+= torch.normal(dataset.y[idx].float(), 0.5)
            #test_noise[idx]+= torch.normal(torch.tensor(0).float(), 0.5)
        #val_noise[self.val_idx].normal_(labels[self.val_idx], 0.1)
        #test_noise[self.test_idx].normal_(labels[self.test_idx], 0.1)
        dataset.x += val_noise
        dataset.x += test_noise
    #统一的数据预处理方式
    logger.info(f"datasets: {args.data_name}, root dir: {args.data_root}, node-level split method: "
                f"{args.data_node_split}, id: {args.data_node_split_id}, "
                f"edge-level split method: {args.data_edge_split}, id: {args.data_edge_split_id}, "
                f"the running time is: {round(set_up_datasets_end_time-set_up_datasets_start_time,4)}s")
    logger.info(f"num_epochs: {args.num_epochs}, early_stop: {args.early_stop}, lr: {args.lr}, weight_decay: {args.weight_decay}")
    logger.info(f"dataset.x.shape: {dataset.x.shape}")
    label_info = max(dataset.y)+1 if dataset.y is not None else -1
    logger.info(f"max(dataset.y)+1: {label_info}")
    logger.info(f"dataset.num_node: {dataset.num_node}")
    logger.info(f"Real edges -> dataset.num_edge: {dataset.num_edge}")
    logger.info(f"min(dataset.adj.data): {min(dataset.adj.data)}")
    logger.info(f"max(dataset.adj.data): {max(dataset.adj.data)}")
    logger.info(f"dataset.adj.data: {dataset.adj.data}")

    if args.data_name not in ("wikitalk", "slashdot", "epinions"):
        model_zoo = ModelZoo(logger, args, dataset, dataset.num_node, dataset.num_features, dataset.num_node_classes, dataset.y, dataset.test_idx, "node")#创建模型
        if args.model_name in ("ugcl"):
            run = NodeClassification(logger, dataset, model_zoo, normalize_times=args.normalize_times, lr=args.lr,
                                     weight_decay=args.weight_decay, epochs=args.num_epochs,
                                     early_stop=args.early_stop, device=device, loss_weight=args.loss_weight)
        elif args.model_name in ("digcl"):
            run = UnsupervisedNodeClassification(logger, dataset, model_zoo, normalize_times=args.normalize_times, lr=args.lr,
                                                 weight_decay=args.weight_decay, epochs=args.num_epochs, 
                                                 logepochs=args.num_val_epochs, early_stop=args.early_stop, device=device)
        elif args.model_name in ("ood"):
            run = OODNodeClassification(logger, dataset, model_zoo, normalize_times=args.normalize_times, lr=args.lr,
                                                 weight_decay=args.weight_decay, epochs=args.num_epochs, 
                                                early_stop=args.early_stop, device=device, walk_times=args.walk_time)
        elif args.model_name in ("sp2"):
            run = Sp2NodeClassification(logger, dataset, model_zoo, normalize_times=args.normalize_times, lr=args.lr,
                                                 weight_decay=args.weight_decay, epochs=args.num_epochs, 
                                                early_stop=args.early_stop, device=device, walk_times=args.walk_time)
        elif args.model_name in ("canet"):
            run = CaNetClassification(logger, args.data_name, dataset, model_zoo, normalize_times=args.normalize_times, lr=args.lr,
                                                 weight_decay=args.weight_decay, epochs=args.num_epochs, 
                                                early_stop=args.early_stop, device=device, walk_times=args.walk_time)
        elif args.model_name in ("spco"):
            run = SpCoClassification(logger, args.hidden_dim, args.data_name, dataset, model_zoo, normalize_times=args.normalize_times, lr=args.lr,
                                                 weight_decay=args.weight_decay, epochs=args.num_epochs, 
                                                early_stop=args.early_stop, device=device, walk_times=args.walk_time)
        elif args.model_name in ("ccassg"):
            run = CCASSGClassification(logger, args.hidden_dim, args.data_name, dataset, model_zoo, normalize_times=args.normalize_times, lr=args.lr,
                                                 weight_decay=args.weight_decay, epochs=args.num_epochs, 
                                                early_stop=args.early_stop, device=device, walk_times=args.walk_time)
        elif args.model_name in ("grace"):
            run = GRACEClassification(logger, args.hidden_dim, args.data_name, dataset, model_zoo, normalize_times=args.normalize_times, lr=args.lr,
                                                 weight_decay=args.weight_decay, epochs=args.num_epochs, 
                                                early_stop=args.early_stop, device=device, walk_times=args.walk_time)
        elif args.model_name in ("srgnn"):#通过gnn_arch控制模型框架
            run = SRGNNNodeClassification(logger, dataset, model_zoo, normalize_times=args.normalize_times, lr=args.lr,
                                                 weight_decay=args.weight_decay, epochs=args.num_epochs, 
                                                early_stop=args.early_stop, device=device)
        elif args.model_name in ("lsrgnn"):#通过gnn_arch控制模型框架
            run = LSRGNNNodeClassification(logger, dataset, model_zoo, normalize_times=args.normalize_times, lr=args.lr,
                                                 weight_decay=args.weight_decay, epochs=args.num_epochs, 
                                                early_stop=args.early_stop, device=device)
        else:
            run = NodeClassification(logger, dataset, model_zoo, normalize_times=args.normalize_times, lr=args.lr,
                                     weight_decay=args.weight_decay, epochs=args.num_epochs,
                                     early_stop=args.early_stop, device=device)
        logger.info("# NodeClassification Params:" + str(get_params(model_zoo.model_init())))
    else:
        raise NotImplementedError
