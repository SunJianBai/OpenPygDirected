# 来源：DiGCN的train_eval.py文件

from __future__ import division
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
from task.utils.link import accuracy
from utils.deterministic import seed_everything

from ..Basetask import BaseTask
from model import get_model

import os
import torch.nn.functional as F
from torch import tensor
from torch.optim import Adam


class LinkPredict(BaseTask):

    def __init__(self, logger, dataset, config_parameter: Union[BaseConfig,dict]) -> None:
        super().__init__(logger, dataset, config_parameter)
        seed_everything(self.task_param["seed"]) if "seed" in self.task_param else None
        self.train_idx, self.valid_idx, self.test_idx = self.dataset.train_index, self.dataset.valid_index, self.dataset.test_index
        # 分别获取train/valid/test-dataset切分
        
        # 给定train、valid、test的索引长度
        train_len = len(self.train_idx)  # 训练集的长度
        valid_len = len(self.valid_idx)   # 验证集的长度
        test_len = len(self.test_idx)   # 测试集的长度
        total_len = train_len + valid_len + test_len  # 总长度
        # 创建train_bool、valid_bool和test_bool张量，千万小心这里必须定义为bool类型的张量，不能定义为整数类型后把1当成True，那样没有划分效果！
        self.train_bool = torch.zeros(total_len, dtype=torch.bool)
        self.valid_bool = torch.zeros(total_len, dtype=torch.bool)
        self.test_bool = torch.zeros(total_len, dtype=torch.bool)

        # 获取数据集的划分
        self.train_bool[:train_len] = True
        self.valid_bool[train_len+1: train_len+valid_len] = True
        self.test_bool[train_len+valid_len+1 : train_len+valid_len+test_len] = True
        
        self.train_dataset = self.dataset[self.train_idx]  # 字典形式
        self.valid_dataset = self.dataset[self.valid_idx]
        self.test_dataset = self.dataset[self.test_idx]  

        # 动态生成基于边的布尔掩码
        if self.model_param["model"] == "dhypr": #dhypr 模型需要基于边的布尔掩码
            num_edges = self.dataset.edge_index.shape[1]
            self.train_edge_mask = torch.zeros(num_edges, dtype=torch.bool)
            self.valid_edge_mask = torch.zeros(num_edges, dtype=torch.bool)
            self.test_edge_mask = torch.zeros(num_edges, dtype=torch.bool)

            self.train_edge_mask[self.train_idx] = True
            self.valid_edge_mask[self.valid_idx] = True
            self.test_edge_mask[self.test_idx] = True

        # 3. 初始化模型
        self.model_param["model_output_dim"] = self.dataset.nb_classes
        self.model_param["model_input_dim"] = self.dataset.features.shape[1]
        self.model = get_model(self.model_param["model"], self.model_param)
        self.model = self.model.to( self.task_param['device'])

        # 4. 训练逻辑
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr= self.task_param["lr"],
            weight_decay= self.task_param["weight_decay"]
        )
        

    def run(self):  
        # 调用模型的 preprocess 方法，确保邻接矩阵和特征被正确预处理
        if self.model_param["model"] == "dhypr":
            self.model.preprocess(self.dataset.adj, self.dataset.features)
        
        torch.cuda.set_device(self.task_param["gpu_no"])
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        valacc, val_losses, accs, durations = [], [], [], []
        print("Num of edges ", self.dataset.edge_index.shape[1])
        for _ in range(self.task_param["runs"]):
            model = self.model
            optimizer = self.optimizer

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            t_start = time.perf_counter()

            best_val_loss = float('inf')
            test_acc = 0
            val_loss_history = []
            flag = 0
            epochs = self.task_param['epochs']
        
            for epoch in range(1, epochs + 1):
                flag = flag + 1
                train_info = self.train_epoch(model=model, optimizer=optimizer, dataset=self.dataset, device=device)
                eval_info = self.eval_epoch(model=model, dataset=self.dataset, device=device)
                eval_info['epoch'] = epoch

                # 添加 logger 输出
                self.logger.info("Epoch: {:03d}, train_loss: {:.4f}, train_acc: {:.2f} %, "
                                 "val_loss: {:.4f}, val_acc: {:.2f} %, test_loss: {:.4f}, test_acc: {:.2f} %".format(
                                     epoch,
                                     train_info['train_loss'], train_info['train_acc'] * 100,
                                     eval_info['eval_loss'], eval_info['eval_acc'] * 100,
                                     eval_info['test_loss'], eval_info['test_acc'] * 100
                                 ))

                if eval_info['eval_loss'] < best_val_loss:
                    best_val_loss = eval_info['eval_loss']
                    val_acc = eval_info['eval_acc']
                    test_acc = eval_info['test_acc']
                val_loss_history.append(eval_info['eval_loss'])
                early_stopping = self.task_param["early_stop"]
                if early_stopping > 0 and epoch > epochs // 2:
                    tmp = tensor(val_loss_history[-(early_stopping + 1):-1])
                    if eval_info['eval_loss'] > tmp.mean().item():
                        break

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            t_end = time.perf_counter()

            valacc.append(val_acc)
            val_losses.append(best_val_loss)
            accs.append(test_acc)
            durations.append(t_end - t_start)

        vacc, loss, acc, duration = tensor(valacc), tensor(val_losses), tensor(accs), tensor(durations)

        print('Val Acc: {:.4f}, Val Loss: {:.4f}, Test Accuracy: {:.4f} ± {:.4f}, Duration: {:.4f}'.
              format(vacc.mean().item(),
                 loss.mean().item(),
                 acc.float().mean().item(),
                 acc.float().std().item(),
                 duration.mean().item()))
        return loss.mean().item(), acc.mean().item(), acc.std().item(), duration.mean().item()

    def train_epoch(self, model, optimizer, dataset, device):    # 注意迁移到LinkPredict类中的时候参数列表里面一定要加上self
        model.train()
        optimizer.zero_grad()
        x = dataset.features.to(device)
        edge_index = dataset.edge_index.to(device)
        labels = dataset.labels.to(device).float()  # 确保 labels 是 Float 类型

        if self.model_param["model"] == "dhypr":
            # 从 edge_index 提取 row 和 col
            row, col = edge_index[0], edge_index[1]
            num_nodes = dataset.nb_nodes
            neg_row = torch.randint(0, num_nodes, (len(row),), device=device)
            neg_col = torch.randint(0, num_nodes, (len(col),), device=device)
            neg_edge_index = torch.stack([neg_row, neg_col], dim=0)

            pos_logits = model(x, edge_index)
            neg_logits = model(x, neg_edge_index)

            pos_labels = torch.ones(pos_logits.size(0), device=device)
            neg_labels = torch.zeros(neg_logits.size(0), device=device)
            logits = torch.cat([pos_logits, neg_logits], dim=0)
            labels = torch.cat([pos_labels, neg_labels], dim=0)

            labels = torch.clamp(labels, min=0, max=1)  # 确保标签范围在 [0, 1]

            # # 打印 logits 和 labels 的前几个值
            # self.logger.info(f"Logits (first 5): {logits[:5].detach().cpu().numpy()}")
            # self.logger.info(f"Labels (first 5): {labels[:5].detach().cpu().numpy()}")

            # 添加数值稳定性处理
            logits = torch.clamp(logits, min=-10, max=10)

            # 添加类别权重
            class_counts = np.bincount(labels.cpu().numpy().astype(int))
            class_weights = torch.tensor(
                [1.0 / class_counts[i] if i in range(len(class_counts)) else 0.0 for i in range(len(class_counts))],
                dtype=torch.float32,
                device=device
            )

            # 计算损失
            loss = F.binary_cross_entropy_with_logits(logits, labels, weight=class_weights[labels.long()])

            # 添加正则化项
            reg_loss = 0.01 * torch.norm(model.c, p=2)
            loss = loss + reg_loss

            preds = (torch.sigmoid(logits) > 0.5).float()
            acc = (preds == labels).float().mean().item()
        else:
            out = model(x, edge_index)
            loss = F.nll_loss(out[self.train_bool], labels[self.train_bool].long())
            preds = out[self.train_bool].max(1)[1]
            acc = preds.eq(labels[self.train_bool].long()).sum().item() / self.train_bool.sum().item()

        loss.backward()

        # 添加梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        return {'train_loss': loss.item(), 'train_acc': acc}
                          
    def eval_epoch(self, model, dataset, device):
        model.eval()

        outs = {}
        x = dataset.features.to(device)
        edge_index = dataset.edge_index.to(device)
        labels = dataset.labels.to(device).float()  # 确保 labels 是 Float 类型

        with torch.no_grad():
            # 针对dhypr模型
            if self.model_param["model"] == "dhypr":
                logits = model(x, edge_index)

                # 使用索引直接过滤 logits 和 labels
                train_logits = logits[self.train_idx]
                train_labels = labels[self.train_idx]
                train_loss = F.binary_cross_entropy_with_logits(train_logits, train_labels).item()
                train_preds = (torch.sigmoid(train_logits) > 0.5).float()
                train_acc = (train_preds == train_labels).float().mean().item()

                eval_logits = logits[self.valid_idx]
                eval_labels = labels[self.valid_idx]
                eval_labels = torch.clamp(eval_labels, min=0, max=1)  # 确保标签范围在 [0, 1]

                # # 打印 logits 和 labels 的前几个值
                # self.logger.info(f"Eval Logits (first 5): {eval_logits[:5].detach().cpu().numpy()}")
                # self.logger.info(f"Eval Labels (first 5): {eval_labels[:5].detach().cpu().numpy()}")

                # 添加数值稳定性处理
                eval_logits = torch.clamp(eval_logits, min=-10, max=10)

                eval_loss = F.binary_cross_entropy_with_logits(eval_logits, eval_labels).item()
                eval_preds = (torch.sigmoid(eval_logits) > 0.5).float()
                eval_acc = (eval_preds == eval_labels).float().mean().item()

                test_logits = logits[self.test_idx]
                test_labels = labels[self.test_idx]
                test_loss = F.binary_cross_entropy_with_logits(test_logits, test_labels).item()
                test_preds = (torch.sigmoid(test_logits) > 0.5).float()
                test_acc = (test_preds == test_labels).float().mean().item()

                # # 添加调试信息
                # self.logger.info(f"Eval Logits (first 5): {eval_logits[:5].detach().cpu().numpy()}")
                # self.logger.info(f"Eval Labels (first 5): {eval_labels[:5].detach().cpu().numpy()}")
            else:
                # 针对其他模型
                logits = model(x, edge_index)
                logits = F.log_softmax(logits, dim=1)

                train_loss = F.nll_loss(logits[self.train_bool], labels[self.train_bool].long()).item()
                train_pred = logits[self.train_bool].max(1)[1]
                train_acc = train_pred.eq(labels[self.train_bool].long()).sum().item() / self.train_bool.sum().item()

                eval_loss = F.nll_loss(logits[self.valid_bool], labels[self.valid_bool].long()).item()
                eval_pred = logits[self.valid_bool].max(1)[1]
                eval_acc = eval_pred.eq(labels[self.valid_bool].long()).sum().item() / self.valid_bool.sum().item()

                test_loss = F.nll_loss(logits[self.test_bool], labels[self.test_bool].long()).item()
                test_pred = logits[self.test_bool].max(1)[1]
                test_acc = test_pred.eq(labels[self.test_bool].long()).sum().item() / self.test_bool.sum().item()

            outs['train_loss'] = train_loss
            outs['train_acc'] = train_acc
            outs['eval_loss'] = eval_loss
            outs['eval_acc'] = eval_acc
            outs['test_loss'] = test_loss
            outs['test_acc'] = test_acc

        return outs
    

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
