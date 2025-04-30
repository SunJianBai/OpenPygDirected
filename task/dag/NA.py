import math
import time
import os
import os.path as osp
from random import shuffle
import torch
from tqdm import tqdm
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

# 根据你的实际项目结构，引入所需的基类和模块
from config.Config import BaseConfig
from model.utils import add_order_info
# from data.utils import dirgraph_collate #临时有问题了
from ..utils.metric import accuracy

from ..Basetask import BaseTask  # 注意：你给出的BaseTask可能在 .../task/BaseTask.py 文件中
from dataset.DASBM_GraphCls.dasbmdataset import DASBMDataset  # 也可能是 from dataset import DASBMDataset
from model import get_model 

from utils.deterministic import seed_everything
# 这里的 report_epoch_wrapper 如果你要保留，可以从你已有的 utils 或其他脚本中导入
# 或者你也可以在 run 函数里直接写打印/记录逻辑

import torch
from torch_geometric.nn import MLP, GINConv, global_add_pool
from torch_sparse import SparseTensor, matmul, set_diag
# 为图分类下游任务提供模型包装器，forward的主体是self.model.forward(data),包装器之后进行global_pool操作

from typing import List, Union
from scipy.sparse import csr_matrix,csc_matrix

class NA(BaseTask):

    def __init__(self, logger, dataset, config_parameter: Union[BaseConfig,dict]) -> None:
        super().__init__(logger, dataset, config_parameter)
        self.loss_func = torch.nn.MSELoss(reduction='sum')
        seed_everything(self.task_param["seed"]) if "seed" in self.task_param else None # task_param、model_param、data_param均自父类BaseTask继承而来
        
        self.train_data = self.dataset.data[:int(self.dataset.g_num*0.9)]
        self.test_data = self.dataset.data[int(self.dataset.g_num*0.9):]
        self.model_param['emb_dim'] = self.dataset.num_vertex_type+2 #在这里通过读取数据集的类别来初始化模型的输出维度
        self.model_param["max_n"] = self.dataset.max_n #在这里通过数据集来初始化模型的输入维度
        self.model_param["nvt"]= self.dataset.num_vertex_type
        self.model = get_model(self.model_param["model"], self.model_param)
        self.model = self.model.to( self.task_param['device'])
        
        # 4. 训练逻辑
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.task_param["lr"],
            weight_decay=self.task_param["weight_decay"]
        )
        

    def run(self):
        
        

        num_epochs = self.task_param['epochs']

        # 开始训练
        for epoch in range(num_epochs):
            t = time.time()
            train_loss, recon_loss, kld_loss = self.train_epoch(
                self.model,
                self.optimizer,
                self.train_data ,
                self.task_param['device'],
                32,
                epoch
            )

            _, acc_valid, pred_rms = self.test(
                self.model,
                self.valid_dataset,
                self.task_param['device']
            )

            _, acc_test, pred_rms = self.test(  # 这里是test部分，其执行步骤与eval部分一致
                self.model,
                self.test_dataset,
                self.task_param['device']
            )
            epoch_time = time.time() - t

            # 如果你需要在每个 epoch 报告日志，可以调用外部工具函数
            # 下面是一个示例，你也可以直接print或使用logging
            self.logger.info("Epoch: {:03d}, loss_train: {:.4f}, recon_loss: {:.2f} %, kld_loss: {:.2f} %, acc_valid: {:.2f} %, "
                                 "acc_test: {:.2f} %, time: {:.4f}s".format(epoch+1, train_loss, recon_loss, kld_loss, acc_valid,
                                                                          acc_test, epoch_time))

            if acc_valid > best_acc_valid:
                best_acc_valid = acc_valid
                acc_test_when_best_valid = acc_test
                best_valid_epoch_id = epoch

        self.logger.info("Training finished!")
        self.logger.info(f'Best Valid Epoch: {best_valid_epoch_id:03d}, Best val: {best_acc_valid:.2f} %, best test: {acc_test_when_best_valid:.2f} %')


        return best_valid_epoch_id, best_acc_valid, acc_test_when_best_valid

    def train_epoch(self, model, optimizer, train_dataset,  device, batch_size, epoch):
        """
        单个 epoch 的训练过程。包括 forward, loss, backward, optimizer step。
        返回该 epoch 在训练集上的平均 loss 和 acc。
        """
        model.train()
        train_loss = 0
        recon_loss = 0
        kld_loss = 0
        pred_loss = 0
        train_dataset = DataLoader(train_dataset, shuffle=True)
        # shuffle(train_dataset)
        pbar = tqdm(train_dataset)
        g_batch = []
        y_batch = []
        for i, g in enumerate(pbar):
            # g = Data(x=x, edge_index=edge_index)
            # if model.startswith('SVAE'):  # for SVAE, g is tensor
            #     g = g.to(device)
            y = g.y
            g = add_order_info(g)
            g_batch.append(g)
            y_batch.append(y)
            if len(g_batch) == batch_size or i == len(train_dataset) - 1:
                optimizer.zero_grad()
                g_batch = model._collate_fn(g_batch)
                # if args.all_gpus:  # does not support predictor yet
                #     loss = net(g_batch).sum()
                #     pbar.set_description('Epoch: %d, loss: %0.4f' % (epoch, loss.item()/len(g_batch)))
                #     recon, kld = 0, 0
                # else:
                mu, logvar = model.encode(g_batch)
                loss, recon, kld = model.loss(mu, logvar, g_batch)
                y_batch = torch.FloatTensor(y_batch).unsqueeze(1).to(device)
                y_pred = model.predictor(mu)
                pred = self.loss_func(y_pred, y_batch)
                loss += pred
                pbar.set_description('Epoch: %d, loss: %0.4f, recon: %0.4f, kld: %0.4f, pred: %0.4f'\
                        % (epoch, loss.item()/len(g_batch), recon.item()/len(g_batch), 
                        kld.item()/len(g_batch), pred/len(g_batch)))
                loss.backward()                
                train_loss += float(loss)
                recon_loss += float(recon)
                kld_loss += float(kld)
                pred_loss += float(pred)
                optimizer.step()
        
        return train_loss, recon_loss, kld_loss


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
        self.logger.info("==================== Results ====================")
        self.logger.info(f"Seeds: {seeds}")
        self.logger.info(f"Test Acc List: {test_acc_list}")
        self.logger.info(f"Mean Test Acc: {mean_acc:.4f}")
        self.logger.info(f"Std  Test Acc: {std_acc:.4f}")
        self.logger.info("========================================================\n")
        
    def test(self, model, test_data, device):
    # test recon accuracy
        model.eval()
        infer_batch_size=128
        encode_times = 10
        decode_times = 10
        Nll = 0
        pred_loss = 0
        n_perfect = 0
        print('Testing begins...')
        pbar = tqdm(test_data)
        g_batch = []
        y_batch = []
        for i, (g, y) in enumerate(pbar):
            if model.startswith('SVAE'):
                g = g.to(device)
            g_batch.append(g)
            y_batch.append(y)
            if len(g_batch) == infer_batch_size or i == len(test_data) - 1:
                g = model._collate_fn(g_batch)
                mu, logvar = model.encode(g)
                _, nll, _ = model.loss(mu, logvar, g)
                pbar.set_description('nll: {:.4f}'.format(nll.item()/len(g_batch)))
                Nll += nll.item()
                g_batch = []
                y_batch = []
        Nll /= len(test_data)
        pred_loss /= len(test_data)
        pred_rmse = math.sqrt(pred_loss)
        acc = n_perfect / (len(test_data) * encode_times * decode_times)
        print('Test average recon loss: {0}, recon accuracy: {1:.4f}, pred rmse: {2:.4f}'.format(
            Nll, acc, pred_rmse))
        return Nll, acc, pred_rmse
