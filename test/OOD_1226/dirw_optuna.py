import argparse
import datetime
import optuna
import os
import time
import warnings
import matplotlib.pyplot as plt

import torch

from configs.data_config import add_data_config
from configs.model_config import add_model_config
from configs.training_config import add_training_config
from datasets.load_data import load_directed_graph
from logger import Logger
from models.model_init import ModelZoo
from utils import seed_everything, get_params
from tasks.node_classification import NodeClassification

warnings.filterwarnings("ignore")


def set_logger(run_id: str):
    log_dir = os.path.join("log", method_name, dataset_name, args.data_node_split)
    logger_name = os.path.join(log_dir, run_id + ".log")
    logger = Logger(logger_name)
    return logger


def objective(trial):
    args.lr = trial.suggest_loguniform('lr', 0.001, 0.01)
    args.weight_decay = trial.suggest_uniform('weight_decay', 0, 1e-3)
    args.dropout = trial.suggest_uniform('dropout', 0, 0.5)
    args.hidden_dim = trial.suggest_int('hidden_dim', 16, 256)
    args.hidden_att_dim = trial.suggest_int('hidden_att_dim', 8, 256)
    args.walk_cof = trial.suggest_uniform('cof', 0.5, 1)
    args.walk_delta = trial.suggest_uniform('delta', 0.01, 0.1)
    args.walk_time = trial.suggest_int('time', 5, 20)
    args.walk_len = trial.suggest_int('len', 2, 6)
    
    now_time = datetime.datetime.now()

    logger = set_logger(f"{now_time}")
    logger.info(f"program start: {now_time}")
    logger.info(f"random seed: {args.seed}")
    seed_everything(args.seed)

    device = torch.device('cuda:{}'.format(args.gpu_id) if (args.use_cuda and torch.cuda.is_available()) else 'cpu')

    # set up datasets
    set_up_datasets_start_time = time.time()
    logger.info(f"Load unsigned & directed & unweighted network: {args.data_name}")
    dataset = load_directed_graph(logger, args, name=args.data_name, root=args.data_root, k=args.data_dimension_k,
                                  node_split=args.data_node_split, edge_split=args.data_edge_split,
                                  node_split_id=args.data_node_split_id, edge_split_id=args.data_edge_split_id)
    set_up_datasets_end_time = time.time()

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

    model_zoo = ModelZoo(logger, args, dataset.num_node, dataset.num_features, dataset.num_node_classes, dataset.y, dataset.test_idx, "node")
    run = NodeClassification(logger, dataset, model_zoo, normalize_times=args.normalize_times, lr=args.lr,
                             weight_decay=args.weight_decay, epochs=args.num_epochs, early_stop=args.early_stop, device=device)
    logger.info("# NodeClassification Params:" + str(get_params(model_zoo.model_init())))

    return run.acc


if __name__ == '__main__':	
    os.environ['MKL_THREADING_LAYER'] = 'GNU'
    os.environ['MKL_SERVICE_FORCE_INTEL'] = '1'

    parser = argparse.ArgumentParser(add_help=False)
    add_data_config(parser)
    add_model_config(parser)
    add_training_config(parser)
    args = parser.parse_args()

    dataset_name = args.data_name
    method_name = args.model_name

    study = optuna.create_study(direction="maximize")

    study.optimize(objective, n_trials=args.n_trials)
    logger = set_logger("best_params")
    logger.info(study.best_params)
    logger.info(study.best_value)
    
    optuna.visualization.matplotlib.plot_param_importances(study)
    if not os.path.exists(f"./pic/"):
        os.makedirs(f"./pic/")
    plt.savefig(f"./pic/{dataset_name}.png")

    # os.system(f"python main_node.py --data_name {dataset_name} --model_name {method_name} --normalize_times 5 "
    #           f"--lr {study.best_params['lr']}  --dropout {study.best_params['dropout']} "
    #           f"--weight_decay {study.best_params['weight_decay']} --hidden_dim {study.best_params['hidden_dim']} "
    #           f"--walk_cof {study.best_params['cof']} --hidden_att_dim {study.best_params['hidden_att_dim']} "
    #           f"--walk_delta {study.best_params['delta']} --walk_time {study.best_params['time']} "
    #           f"--walk_len {study.best_params['len']}")

    # os.system(f"python main_node.py --data_name {dataset_name} --model_name {method_name} --normalize_times 5 "
    #           f"--lr {study.best_params['lr']} --weight_decay {study.best_params['weight_decay']} "
    #           f"--walk_delta {study.best_params['delta']}")
