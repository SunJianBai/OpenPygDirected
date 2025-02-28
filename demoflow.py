import sys

from dataset.utils.load_data import load_directed_graph
sys.path.append("../../")
import os

# import OpenPygDirected # type: ignore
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

#  tune函数将训练流程函数作为优化目标函数进行调用
def ray_tune(config_obj):
    ##################################################
    tune_parameter_config = config_obj.param
    use_wandb_flag = tune_parameter_config.get("wandb", False)

    metric_early_stop = "acc_valid"
    mode_early_stop = "max"

    metric_final = "best_acc_valid"
    mode_final = "max"

    # 模型结构配置
    # project_name > group_name > job_type_name
    ray_tune_project_name = "benchmark_MalNetTiny_GraphCls"
    ray_tune_group_name = ""
    ray_tune_job_type_name = tune_parameter_config["model_param"]["model"]

    # wandb记录任务分组配置
    wandb_online_mode_str = "offline"    
    ray_res_name = ray_tune_project_name + "_" + ray_tune_group_name + "_" + ray_tune_job_type_name

    ##################################################    
    os.environ.setdefault("WANDB_MODE", wandb_online_mode_str)
    os.environ.setdefault("RAY_RUNTIME_ENV_IGNORE_GITIGNORE", "1") # 保证存在gitignore文件的包能正确上传pycache从而正确导入
    # 上面的做法会导致把整个OpenPygDirected中的所有东西都传上去，太大，按照文档中使用excludes较麻烦 https://docs.ray.io/en/latest/ray-core/handling-dependencies.html
    # 最好使用只记录py文件的gitignore文件操作，这样能保证上传的模块包不会太大。
    # jztomod 在这里注册需要直接在tune-object函数中使用的自定义模块:ModelZoo, Utils等
    print("这里注册自定义的非标准模块。")
    exclude_list = ["modelPreprocess/", "processed/", "raw/"]
    ray.init(
        runtime_env={"env_vars": {"WANDB_MODE": wandb_online_mode_str}, "excludes": exclude_list, "py_modules": [OpenPygDirected]} # , "WANDB_API_KEY": "abcd"
        
    )    # OpenPygDirected
    
    reporter = CLIReporter(parameter_columns=['model'],metric_columns=['acc_valid', 'acc_test', 'best_acc_valid'])
    scheduler = ASHAScheduler(
        max_t=30,
        grace_period=10,
        reduction_factor=2)
    # max_t和grace_period的单位是epoch，当且仅当GraphCls类的run函数中每个epoch调用一次uniform_metric_report
    hyperopt_search = HyperOptSearch(tune_parameter_config, metric=metric_early_stop, mode=mode_early_stop)
    metrics_exclude_list = ["iterations_since_restore", "time_since_restore", "time_this_iter_s", "time_total_s", "timestamp", "training_iteration"]
    num_samples= config_obj["task_param"]["num_samples"]

    call_back_func = None
    if use_wandb_flag:
        call_back_func = [WandbLoggerCallback(project=ray_tune_project_name, group=ray_tune_group_name,excludes=metrics_exclude_list, job_type = ray_tune_job_type_name)]

    tuner = tune.Tuner(
        tune.with_resources(
            tune.with_parameters(run_objfunc),
            resources={'cpu': 4, 'gpu': 0.2}
        ),        
        # tune.with_parameters(run_tune_SelfCit, datasetObj = datasetObj) ,
        tune_config=tune.TuneConfig(
            metric=metric_early_stop,
            mode=mode_early_stop,
            scheduler=scheduler,
            num_samples=num_samples,
            search_alg=hyperopt_search,   
            max_concurrent_trials = 4
        ),
        # storage_path="~/ray_results"
        run_config=RunConfig(name=ray_res_name, progress_reporter=reporter, log_to_file=True, callbacks=call_back_func),
    )    
    results = tuner.fit()
    best_result = results.get_best_result(metric_final, mode_final)
    print("最好的评估指标是: ",best_result.metrics)
    # trial_config_str = "Best valid trial config: {}".format(best_result.config)
    best_trial_config_str = json.dumps(best_result.config, indent=4)
    print(best_trial_config_str) # 注意要拿到那个trial_id
    path_config_str = "best valid trial path is: "+best_result.path
    print(path_config_str )
    maintunelog(best_trial_config_str)
    maintunelog(path_config_str)

def maintunelog(logstr, logfilename = "./maintune.log"):
    logstr = logstr.encode('utf-8')
    with open(logfilename, 'wb',  buffering=0) as f:
        f.write(logstr)


def run_objfunc(config_parameter):
    task = GraphCls(config_parameter)
    task.run()
    return


if __name__ == "__main__":
    # 假设你已有相应的 DASBMConfig，或直接用 BaseConfig
# 获取当前文件所在的路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    config = BaseConfig(root_dir=current_dir)
    conf_file_name = "config_MalNetTiny_runs_graphcls.py"
    # "config_DASBM_runs_graphcls.py", "config_MalNetTiny_runs_graphcls.py", "config_MalNetTiny_tune_graphcls.py"
    conf_file_relative_path = os.path.join("config","graphCls", conf_file_name)
    config.load_config_file(conf_file_relative_path)    
    #提前加载数据集，将数据集与任务加载分开
    data_config =config["data_param"]
    dataset = load_directed_graph( data_config, data_config["dataset_name"], data_config["dataset_path"], data_config["dataset_name"], data_config["dataset_name"], data_config["dataset_name"], data_config["dataset_name"], data_config["dataset_name"])
    
    task = GraphCls(dataset,config)
    if config.task_param["launch_mode"] == 2:
        ray_tune(config)
    else:
        # task = GraphCls(config)
        if config.task_param["launch_mode"] == 1:
            task.runs_norm()
        elif config.task_param["launch_mode"] == 0:
            task.run()
            
