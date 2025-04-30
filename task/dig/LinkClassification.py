import time

import numpy as np
import torch
import torch.nn as nn
from scipy.sparse import csr_matrix
from torch.optim import Adam
from torch.utils.data import DataLoader

# 根据实际需要引入基类
from typing import List, Union
from config.Config import BaseConfig

from ..Basetask import BaseTask
from ..utils.link import link_cls_train
from ..utils.link import link_cls_evaluate
from ..utils.link import link_cls_mini_batch_train
from ..utils.link import link_cls_mini_batch_evaluate

from model import get_model 

class LinkClassification(BaseTask):
    def __init__(self, logger, dataset, config_parameter: Union[BaseConfig,dict], loss_fn=nn.CrossEntropyLoss(),
                train_batch_size=None, eval_batch_size=None) -> None:
        super(LinkClassification, self).__init__(logger, dataset, config_parameter)
        
        # 1、加载参数列表并对dataset.adj进行预处理
        self.logger = logger
        self.normalize_times = self.task_param["normalize_times"]
        self.normalize_record = {"val_acc": [], "test_acc": []}
        dataset.adj = csr_matrix((dataset.observed_edge_weight, (dataset.observed_edge_idx[0], dataset.observed_edge_idx[1])), shape=(dataset.nb_nodes, dataset.nb_nodes))
        self.dataset = dataset

        # 2、获取关键参数
        self.train_query_edges = self.dataset.train_edge_pairs_idx
        self.train_labels = self.dataset.train_edge_pairs_label
        self.val_query_edges = self.dataset.val_edge_pairs_idx
        self.val_labels = self.dataset.val_edge_pairs_label
        self.test_query_edges = self.dataset.test_edge_pairs_idx
        self.test_labels = self.dataset.test_edge_pairs_label

        # 3、初始化模型
        self.model = get_model(self.model_param["model"], self.model_param)
        self.optimizer = Adam(self.model.parameters(), lr=self.task_param["lr"],
            weight_decay=self.task_param["weight_decay"])
        self.epochs = self.task_param['epochs']
        self.early_stop = self.task_param["early_stop"]
        self.loss_fn = loss_fn
        self.device = self.task_param['device']

        self.mini_batch = False
        if train_batch_size is not None:
            self.mini_batch = True
            logger.info(f"Mini-batch training size: {train_batch_size}, eval and test size: {eval_batch_size}")
            self.train_loader = DataLoader(
                range(self.train_query_edges.shape[0]), batch_size=train_batch_size, shuffle=True, drop_last=False)
            self.val_loader = DataLoader(
                range(self.val_query_edges.shape[0]), batch_size=eval_batch_size, shuffle=False, drop_last=False)
            self.test_loader = DataLoader(
                range(self.test_query_edges.shape[0]), batch_size=eval_batch_size, shuffle=False, drop_last=False)
            self.all_eval_loader = DataLoader(
                range(self.dataset.num_node), batch_size=eval_batch_size, shuffle=False, drop_last=False)

        for i in range(self.normalize_times):
            if i == 0: normalize_times_st = time.time()
            else: 
                self.model = self.model_zoo.model_init()
                self.optimizer = Adam(self.model.parameters(), lr=self.task_param["lr"],
                        weight_decay=self.task_param["weight_decay"])
            self.acc = self.run()
        
        if self.normalize_times > 1:
            logger.info("Optimization Finished!")
            logger.info("Total training time is: {:.4f}s".format(time.time() -   normalize_times_st))
            logger.info("Mean Val ± Std Val: {}±{}, Mean Test ± Std Test: {}±{}".format(
                round(np.mean(self.normalize_record["val_acc"]), 4),
                round(np.std(self.normalize_record["val_acc"], ddof=1), 4),
                round(np.mean(self.normalize_record["test_acc"]), 4),
                round(np.std(self.normalize_record["test_acc"], ddof=1), 4)))

    def run(self):  # 这是源代码的execute函数
        pre_time_st = time.time()
        # 这里涉及到数据的预处理，暂时只支持lightdic模型
        self.model.preprocess(self.dataset.adj, self.dataset.features)
        pre_time_ed = time.time()

        if self.normalize_times == 1:
            self.logger.info(f"Preprocessing done in {(pre_time_ed - pre_time_st):.4f}s")

        # 设置模型运行设备并对数据集进行划分
        self.model = self.model.to(self.device)
        self.train_labels = self.train_labels.to(self.device)
        self.val_labels = self.val_labels.to(self.device)
        self.test_labels = self.test_labels.to(self.device)

        t_total = time.time()
        best_val = 0.
        best_test = 0.
        stop = 0
        for epoch in range(self.epochs):
            if stop > self.early_stop:
                # self.logger.info("Early stop!")
                break
            t = time.time()
            if self.mini_batch is False:
                loss_train, acc_train = link_cls_train(self.model, self.train_query_edges, self.train_labels, self.device,
                                                self.optimizer, self.loss_fn)
                acc_val, acc_test = link_cls_evaluate(self.model, self.val_query_edges, self.test_query_edges, 
                                                self.val_labels, self.test_labels, self.device)
            else:
                loss_train, acc_train = link_cls_mini_batch_train(self.model, self.train_query_edges, self.train_loader,
                                                        self.train_labels, self.device, self.optimizer, self.loss_fn)
                acc_val, acc_test = link_cls_mini_batch_evaluate(self.model, self.val_query_edges, self.val_loader,
                                                        self.test_query_edges, self.test_loader, self.val_labels, self.test_labels,
                                                        self.device)

            if self.normalize_times == 1:
                self.logger.info("Epoch: {:03d}, loss_train: {:.4f}, acc_train: {:.4f}, acc_val: {:.4f}, "
                                "acc_test: {:.4f}, time: {:.4f}s".format(epoch+1, loss_train, acc_train, acc_val, acc_test, time.time() - t))

            if acc_val > best_val:
                best_val = acc_val
                best_test = acc_test
                stop = 0
            stop += 1

        if self.normalize_times == 1:
            self.logger.info("Optimization Finished!")
            self.logger.info("Total training time is: {:.4f}s".format(time.time() - t_total))
            self.logger.info(f'Best val: {best_val:.4f}, best test: {best_test:.4f}')
        self.normalize_record["val_acc"].append(best_val)
        self.normalize_record["test_acc"].append(best_test)

        return best_test
    
    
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
            # print(f"\n[runs_norm] 正在使用随机种子: {seed} 进行训练...")
            self.logger.info("[runs_norm] using random seed: {:02d} training...".format(seed))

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

        # print("\n==================== 多次运行统计结果 ====================")
        # print(f"Seeds: {seeds}")
        # print(f"Test Acc List: {test_acc_list}")
        # print(f"Mean Test Acc: {mean_acc:.4f}")
        # print(f"Std  Test Acc: {std_acc:.4f}")
        # print("========================================================\n")
        self.logger.info("==================== Results ====================")
        self.logger.info(f"Seeds: {seeds}")
        self.logger.info(f"Test Acc List: {test_acc_list}")
        self.logger.info(f"Mean Test Acc: {mean_acc:.4f}")
        self.logger.info(f"Std  Test Acc: {std_acc:.4f}")
        self.logger.info("========================================================\n")