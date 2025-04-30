import time
import os
import os.path as osp
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from ..dataset.NA.dataset import NADataset

import ray
from ray import train, tune

# 根据你的实际项目结构，引入所需的基类和模块
from ..config.BaseConfig import BaseConfig
from .Task import BaseTask  # 注意：你给出的BaseTask可能在 .../task/BaseTask.py 文件中
# from ..dataset.DASBM_GraphCls.dataset import DASBMDataset  # 也可能是 from dataset import DASBMDataset
from ..ModelZoo import get_model as modelzoo_get_model  
# from torch_geometric.datasets import MalNetTiny
from ..dataset.MalNetTiny.maldataset import MalNetTinyDataset

from ..Utils.deterministic import seed_everything
# 这里的 report_epoch_wrapper 如果你要保留，可以从你已有的 utils 或其他脚本中导入
# 或者你也可以在 run 函数里直接写打印/记录逻辑


def instance2item(var):
    return_var = None
    if isinstance(var, torch.Tensor):
        # 确保Tensor是单元素的，否则.item()会报错
        if var.numel() == 1:
            return_var = var.item()
        else:
            raise ValueError("Tensor must be a single element to convert to float.")   
    elif isinstance(var, float) or isinstance(var, int):
        return_var = var 
    else:
        raise TypeError("Unsupported type. Only float and torch.Tensor are accepted.")
    return return_var

def uniform_metric_report(launch_mode , epochs, best_rmse_valid, rmse_test_when_best_valid, best_valid_epoch_id, loss_train, loss_valid, loss_test, rmse_train, rmse_valid,  rmse_test, pearson_train, pearson_valid, pearson_test ):
    if launch_mode == 2:
        train.report({
            "epochs" : epochs,
            "loss_train": loss_train,
            "loss_valid": loss_valid,
            "loss_test": loss_test,
            "rmse_train": rmse_train,
            "rmse_valid": rmse_valid,            
            "rmse_test": rmse_test,
            "pearson_train": pearson_train,
            "pearson_valid": pearson_valid,
            "pearson_test": pearson_test,
            "best_rmse_valid": best_rmse_valid,
            "rmse_test_when_best_valid": rmse_test_when_best_valid,
            "best_valid_epoch_id": best_valid_epoch_id
            }) 
    else:
        print("cur epochs:  ",'Epoch: {:04d}'.format(epochs) ) 
        print("loss: ",'loss_train: {:.6f}'.format(loss_train),'loss_valid: {:.6f}'.format(loss_valid), 'loss_test: {:.6f}'.format(loss_test))
        print("RMSE: ",'rmse_train: {:.6f}'.format(rmse_train),'rmse_valid: {:.6f}'.format(rmse_valid), 'rmse_test: {:.6f}'.format(rmse_test))
        print("Pearson: ",'pearson_train: {:.6f}'.format(pearson_train),'pearson_valid: {:.6f}'.format(pearson_valid), 'pearson_test: {:.6f}'.format(pearson_test))
    

import torch
from torch_geometric.nn import MLP, GINConv, global_add_pool
# 为图分类下游任务提供模型包装器，forward的主体是self.model.forward(data),包装器之后进行global_pool操作

class GraphRegWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
    
    def forward(self, data):
        batch = data.batch
        z = self.model(data)
        graph_z = global_add_pool(z, batch)
        return graph_z

from typing import List, Union

class GraphReg(BaseTask):
    """
    图分类任务示例类，继承自 BaseTask。

    需要在 run 函数中完成的流程:
    1. 根据 config 初始化数据集(包括划分 train/valid/test)
    2. 初始化模型
    3. 执行模型需要的 preprocess（如果有）
    4. 训练循环 (train_epoch)
    5. 验证、测试 (eval_epoch)
    6. 日志输出或其他可视化记录
    7. (可选) 多次 run 的平均/方差 (runs_norm)
    """
    def __init__(self, config_parameter: Union[BaseConfig,dict]) -> None:
        super().__init__(config_parameter)
        self.loss_func = torch.nn.MSELoss()
        self.eval_metrics = ["RMSE", "Pearson"]

    def run(self):
        """
        完整的图分类训练流程，建议在此方法内：
        1. 从 self.config 里获取 data_param, model_param, task_param 等必要信息
        2. 初始化并加载数据集 (DASBMDataset)
        3. 划分 train, valid, test
        4. 创建模型，执行模型 preprocess
        5. 训练循环 -> 在 train_epoch 中进行
        6. 评估（valid, test）-> 在 eval_epoch 中进行
        7. 打印或记录指标
        """
        # 1. 读取配置
        task_param = self.config["task_param"]
        model_param = self.config["model_param"]
        data_param = self.config["data_param"]

        # 固定随机种子，保证实验可复现
        seed_everything(task_param["seed"]) if "seed" in task_param else None

        # 2. 初始化并加载数据集
        
        dataset_name = data_param["dataset_name"]
        # 要求具体下游任务数据集加载的根路径位于storage/数据集名称/data
        dataset_path = data_param["dataset_path"]


        # 根据配置文件的指示加载不同的数据集
        if dataset_name == "DASBM_Graph":
            num_nodes_per_block_mean = data_param["num_nodes_per_block_mean"]
            prob_in_mean = data_param["prob_in_mean"]
            prob_next_mean = data_param["prob_next_mean"]
            prob_out_mean = data_param["prob_out_mean"]            
            dataset = DASBMDataset(
            num_nodes_per_block_mean,
            prob_in_mean,
            prob_next_mean,
            prob_out_mean,
            root=dataset_path
            )
            # 获取划分索引
            train_idx, valid_idx, test_idx = dataset.train_idx, dataset.valid_idx, dataset.test_idx
            # 分别获取train/valid/test-dataset切分
            train_dataset = dataset[train_idx]
            valid_dataset = dataset[valid_idx]
            test_dataset = dataset[test_idx]             
        elif dataset_name == "NA": 
            dataset = NADataset(rootstr=dataset_path)
            # 获取划分索引
            train_idx, valid_idx, test_idx = dataset.train_idx, dataset.valid_idx, dataset.test_idx
            # 分别获取train/valid/test-dataset切分
            train_dataset = dataset[train_idx]
            valid_dataset = dataset[valid_idx]
            test_dataset = dataset[test_idx]              

        else:
            raise ValueError(f"Dataset {dataset_name} not supported")


        # 构建 DataLoader
        train_loader = DataLoader(train_dataset,
                                  batch_size=task_param['batch_size'],
                                  shuffle=True,
                                  num_workers=2)
        val_loader = DataLoader(valid_dataset,
                                batch_size=task_param['batch_size'],
                                shuffle=False,
                                num_workers=2)
        test_loader = DataLoader(test_dataset,
                                 batch_size=task_param['batch_size'],
                                 shuffle=False,
                                 num_workers=2)

        # 3. 初始化模型
        model = modelzoo_get_model(model_param["model"], model_param)
        model = model.to(task_param['device'])

        # （可选）模型特定的 preprocess
        need_preprocess = model_param.get("model_preprocess_flag", False)
        if need_preprocess:
            # 例如存放 preprocess 结果的路径
            # 计算模型特定预处理时间
            start_time = time.time()
            os.makedirs(data_param["model_preprocess_root_dir"], exist_ok=True)
            model.preprocess(dataset, data_param["model_preprocess_root_dir"])
            end_time = time.time()
            model_name = model_param["model"]
            print(f"{model_name} preprocess time: {end_time - start_time}")

        # 如果你有封装好的 Wrapper，也可在此包裹模型
        # from .GraphClsWrapper import GraphClsWrapper
        # model = GraphClsWrapper(model)

        # GNN 输入(X,E) 输出Z, Z是更新后的节点特征
        # 边级别任务中，需要根据查询的边[u,v]对Zu和Zv向量进行拼接得到边级别的特征
        # 图级别的任务中，需要对Z进行图级别的加权平均，得到图级别的特征。
        # 根据下游任务的需求对模型进行包装
        if model_param["model"] != "dagmamba" and model_param["model"] != "dagMambaHybridPe":
            model = GraphRegWrapper(model).to(task_param['device'])
        # dagmamba默认直接读出图级别的特征，根据传播方向读出sink source nodes


        # 4. 训练逻辑
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=task_param["lr"],
            weight_decay=task_param["weight_decay"]
        )

        best_rmse_valid = 0.0
        rmse_test_when_best_valid = 0.0
        best_pearson_valid = 0.0
        best_valid_epoch_id = 0
        num_epochs = task_param['epochs']

        # 开始训练
        for epoch in range(num_epochs):
            loss_train, rmse_train, pearson_train = self.train_epoch(
                model,
                optimizer,
                train_loader,
                task_param['device']
            )

            loss_valid, rmse_valid, pearson_valid = self.eval_epoch(
                model,
                val_loader,
                task_param['device']
            )

            loss_test, rmse_test, pearson_test = self.eval_epoch(
                model,
                test_loader,
                task_param['device']
            )

            # 如果你需要在每个 epoch 报告日志，可以调用外部工具函数
            # 下面是一个示例，你也可以直接print或使用logging

            # jztodo now 现在必须把best_acc-valid在这里进行转换。

            uniform_metric_report(
                launch_mode=task_param.get("launch_mode", 0),
                epochs=epoch,
                best_rmse_valid=instance2item(best_rmse_valid),
                rmse_test_when_best_valid=instance2item(rmse_test_when_best_valid),
                best_valid_epoch_id=instance2item(best_valid_epoch_id),
                loss_train=instance2item(loss_train),
                loss_valid=instance2item(loss_valid),
                loss_test=instance2item(loss_test),
                rmse_train=instance2item(rmse_train),
                rmse_valid=instance2item(rmse_valid),
                rmse_test=instance2item(rmse_test),
                pearson_train=instance2item(pearson_train),
                pearson_valid=instance2item(pearson_valid),
                pearson_test=instance2item(pearson_test),
            )


            # 找到当前最好验证集精度，并保存对应测试精度
        if rmse_valid < best_rmse_valid:
            best_rmse_valid = rmse_valid
            rmse_test_when_best_valid = rmse_test
            best_pearson_valid = pearson_valid
            best_valid_epoch_id = epoch

        print("Training finished!")
        print("Best Valid Epoch:", best_valid_epoch_id)
        print("Best Valid RMSE:", best_rmse_valid)
        print("Test RMSE when Best Valid:", rmse_test_when_best_valid)
        print("Test Pearson when Best Valid:", best_pearson_valid)

        return best_valid_epoch_id, best_rmse_valid, rmse_test_when_best_valid

    def train_epoch(self, model, optimizer, train_loader, device):
        model.train()
        total_loss = 0.0
        all_preds = []
        all_labels = []
        total_examples = 0

        for data_batch in train_loader:
            data_batch = data_batch.to(device)
            optimizer.zero_grad()
            out = model(data_batch).squeeze()
            labels = data_batch.y.float()
            loss = self.loss_func(out, labels)
            loss.backward()
            optimizer.step()

            all_preds.append(out.detach().cpu())
            all_labels.append(labels.detach().cpu())
            total_examples += data_batch.num_graphs
            total_loss += loss.item() * data_batch.num_graphs

        avg_loss = total_loss / total_examples
        all_preds = torch.cat(all_preds)
        all_labels = torch.cat(all_labels)
        mse = F.mse_loss(all_preds, all_labels)
        rmse = torch.sqrt(mse)
        pearson = torch.corrcoef(torch.stack([all_preds, all_labels]))[0, 1].item()

        return avg_loss, rmse.item(), pearson

    @torch.no_grad()
    def eval_epoch(self, model, eval_loader, device):
        model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []
        total_examples = 0

        for data_batch in eval_loader:
            data_batch = data_batch.to(device)
            out = model(data_batch).squeeze()
            labels = data_batch.y.float()
            loss = self.loss_func(out, labels)

            all_preds.append(out.detach().cpu())
            all_labels.append(labels.detach().cpu())
            total_examples += data_batch.num_graphs
            total_loss += loss.item() * data_batch.num_graphs

        avg_loss = total_loss / total_examples
        all_preds = torch.cat(all_preds)
        all_labels = torch.cat(all_labels)
        mse = F.mse_loss(all_preds, all_labels)
        rmse = torch.sqrt(mse)
        pearson = torch.corrcoef(torch.stack([all_preds, all_labels]))[0, 1].item()

        return avg_loss, rmse.item(), pearson


    def runs_norm(self):
        """
        多次运行实验，统计 Test 上的平均精度和方差。
        随机数种子列表会在 self.config["task_param"]["seeds"] 中给出。
        """
        import numpy as np

        # 读取在配置文件里定义好的随机种子列表
        seeds = self.config["task_param"].get("seeds", [])
        if not seeds:
            print("[runs_norm] 未在 task_param 中找到 'seeds' 列表，无法执行多次实验。")
            return

        # 用于保存多次运行的测试集精度
        test_acc_list = []

        # 记录原先的 seed（如果有）
        original_seed = self.config["task_param"].get("seed", None)

        # 逐个种子进行实验
        for seed in seeds:
            print(f"\n[runs_norm] 正在使用随机种子: {seed} 进行训练...")

            # 设置当前 run 的随机种子
            self.config["task_param"]["seed"] = seed

            # 调用单次训练流程，获取最终 test 精度
            _, _, acc_test_when_best_valid = self.run()

            # 记录本次试验的 test 精度
            test_acc_list.append(acc_test_when_best_valid)

        # 还原之前的 seed（可选）
        if original_seed is not None:
            self.config["task_param"]["seed"] = original_seed

        # 将结果转换为 NumPy，计算平均和标准差
        test_acc_array = np.array(test_acc_list)
        mean_acc = test_acc_array.mean()
        std_acc = test_acc_array.std()

        print("\n==================== 多次运行统计结果 ====================")
        print(f"Seeds: {seeds}")
        print(f"Test Acc List: {test_acc_list}")
        print(f"Mean Test Acc: {mean_acc:.4f}")
        print(f"Std  Test Acc: {std_acc:.4f}")
        print("========================================================\n")
