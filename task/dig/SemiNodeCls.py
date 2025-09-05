import time
import os
import os.path as osp

import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
import igraph

# 根据你的实际项目结构，引入所需的基类和模块
from config.Config import BaseConfig
from task.utils.utils import compute_chebyshev_laplacians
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




class SemiNodeCls(BaseTask):

    def __init__(self, logger, dataset, config_parameter: Union[BaseConfig,dict]) -> None:
        super().__init__(logger, dataset, config_parameter)
        self.loss_func = torch.nn.CrossEntropyLoss()
        seed_everything(self.task_param["seed"]) if "seed" in self.task_param else None # task_param、model_param、data_param均自父类BaseTask继承而来
        self.train_idx, self.valid_idx, self.test_idx = self.dataset.train_index, self.dataset.valid_index, self.dataset.test_index
        
        # 给定train、valid、test的索引长度
        train_len = len(self.train_idx)  # 训练集的长度
        valid_len = len(self.valid_idx)   # 验证集的长度
        test_len = len(self.test_idx)   # 测试集的长度
        total_len = train_len + valid_len + test_len  # 总长度
        # 创建train_bool、valid_bool和test_bool张量
        self.train_bool = torch.zeros(total_len, dtype=torch.int32)
        self.valid_bool = torch.zeros(total_len, dtype=torch.int32)
        self.test_bool = torch.zeros(total_len, dtype=torch.int32)
        # 获取数据集的划分
        self.train_bool[:train_len] = 1
        self.valid_bool[train_len+1: train_len+valid_len] = 1
        self.test_bool[train_len+valid_len+1 : train_len+valid_len+test_len]
        
        self.train_dataset = self.dataset[self.train_idx]  # 字典形式
        self.valid_dataset = self.dataset[self.valid_idx]
        self.test_dataset = self.dataset[self.test_idx]  

        # 3. 初始化模型
        self.model_param["model_output_dim"] = self.dataset.nb_classes #在这里通过读取数据集的类别来初始化模型的输出维度
        self.model_param["model_input_dim"] = self.dataset.features.shape[1] #在这里通过数据集来初始化模型的输入维度
        self.model_param["num_nodes"]= self.dataset.features.shape[0]# 邻接矩阵的虚部
        
        # (magnet)将邻接矩阵转换为 torch 稀疏张量
        # adj = self.dataset.adj  # 假设 adj 是一个 scipy.sparse 矩阵
        # self.model_param["X_real"] = torch.FloatTensor(self.dataset.features).to(self.task_param['device'])
        # self.model_param["X_imag"] = torch.zeros_like(self.model_param["X_real"])
        # self.model_param["L_real"], self.model_param["L_img"] = compute_chebyshev_laplacians(self.dataset.adj, self.model_param["K"])
        self.model = get_model(self.model_param["model"], self.model_param)
        self.model = self.model.to( self.task_param['device'])
        
        # 4. 训练逻辑
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.task_param["lr"],
            weight_decay=self.task_param["weight_decay"]
        )
        

    def run(self):
        #如果模型是A2DUG则需要一些预处理
        # if self.model_param["model"]== 'a2dug':
        #     self.model.preprocess(self.dataset)
        #     self.model.create_batch(self.dataset, self.task_param["batch_size"])
            
        # 数据预处理接口
        if self.model_param["model"] in ['adpa', 'lightdic']:
            adj = csr_matrix(self.dataset.adj)
            self.model.preprocess(adj, self.dataset.features)
        elif self.model_param["model"] == 'dhypr':
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            features = scaler.fit_transform(self.dataset.features)
            self.processed_feature = torch.FloatTensor(features)
            self.model.preprocess(self.dataset.adj, self.dataset.features)
        best_acc_valid = 0.0
        acc_test_when_best_valid = 0.0
        best_valid_epoch_id = 0
        num_epochs = self.task_param['epochs']

        # 开始训练
        for epoch in range(num_epochs):
            t = time.time()
            loss_train, acc_train = self.train_epoch(
                self.model,
                self.optimizer,
                self.train_dataset,
                self.train_bool, 
                self.task_param['device']
            )

            loss_valid, acc_valid = self.eval_epoch(
                self.model,
                self.valid_dataset,
                self.valid_bool, 
                self.task_param['device']
            )

            loss_test, acc_test = self.test_epoch(  # 这里是test部分，其执行步骤与eval部分一致
                self.model,
                self.test_dataset,
                self.test_bool, 
                self.task_param['device']
            )
            epoch_time = time.time() - t

            # 如果你需要在每个 epoch 报告日志，可以调用外部工具函数
            # 下面是一个示例，你也可以直接print或使用logging
            self.logger.info("Epoch: {:03d}, loss_train: {:.4f}, acc_train: {:.2f} %, acc_valid: {:.2f} %, "
                                 "acc_test: {:.2f} %, time: {:.4f}s".format(epoch+1, loss_train, acc_train, acc_valid,
                                                                          acc_test, epoch_time))

            if acc_valid > best_acc_valid:
                best_acc_valid = acc_valid
                acc_test_when_best_valid = acc_test
                best_valid_epoch_id = epoch

        self.logger.info("Training finished!")
        self.logger.info(f'Best Valid Epoch: {best_valid_epoch_id:03d}, Best val: {best_acc_valid:.2f} %, best test: {acc_test_when_best_valid:.2f} %')


        return best_valid_epoch_id, best_acc_valid, acc_test_when_best_valid

    def train_epoch(self, model, optimizer, train_dataset, idx_bool, device):
        """
        单个 epoch 的训练过程。包括 forward, loss, backward, optimizer step。
        返回该 epoch 在训练集上的平均 loss 和 acc。
        """
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_examples = 0

        # for data_batch in train_loader:
        # data_batch = data_batch.to(device)
        # train_dataset = train_dataset.to(device)
        x =train_dataset["features"].to(device)
        edge_index = train_dataset["edge_index"].to(device)
        num_nodes = train_dataset["features"].shape[0]
        row = edge_index[0]
        col = edge_index[1]
        valid_mask = (row < num_nodes) & (col < num_nodes)
        row = row[valid_mask]
        col = col[valid_mask]
        idx = idx_bool.clone().detach()
        A = train_dataset["adj"]
        A_di = SparseTensor(row=row, col=col,
                         sparse_sizes=(num_nodes, num_nodes)
                        )
        A_di_t = A_di.t()  # 转置有向邻接矩阵
       # list_adj = x[self.test_bool]
        st = self.train_idx[0]
        end = self.train_idx[-1]+1
        optimizer.zero_grad()
        
        
        # 前向传播分类接口
        if self.model_param["model"] =='digae':
            out = model(x, edge_index) # 在这里调用了模型的前向传播接口
        elif self.model_param["model"] in ['adpa', 'lightdic']:
            out = model(idx, device)
        elif self.model_param["model"] == 'a2dug':
            # 假设 A 是 csc_matrix 格式
            A = csr_matrix(A)

            # 将 scipy 的稀疏矩阵转换为 torch_sparse 的 SparseTensor
            row = torch.tensor(A.tocoo().row, dtype=torch.long)
            col = torch.tensor(A.tocoo().col, dtype=torch.long)
            value = torch.tensor(A.tocoo().data, dtype=torch.float)

            # 构造 SparseTensor
            A= SparseTensor(row=row, col=col, value=value, sparse_sizes=(A.shape[0], A.shape[1])).to(device)
            
            list_adj = []
            # 获取模型的配置参数
            num_layers = self.model_param["num_layers"]
            wo_undirected = self.model_param.get("wo_undirected", False)
            wo_directed = self.model_param.get("wo_directed", False)
            wo_transpose = self.model_param.get("wo_transpose", False)
            
            # 添加初始特征到 list_adj
            list_adj.append(x)
            

            for layer in range(num_layers*2):  # 从第 1 层开始传播
                #if not wo_undirected:
                    # 使用无向邻接矩阵传播
                    x = matmul(A + A.t(), x)  # A + A.T 表示无向邻接矩阵
                    list_adj.append(x)  # 将传播后的特征加入 list_adj
                
                #if not wo_directed:
                    # 使用有向邻接矩阵传播
                    x = matmul(A_di, x)  # A_di 表示有向邻接矩阵
                    list_adj.append(x)  # 将传播后的特征加入 list_adj
                
                #if not wo_transpose:
                    # 使用转置有向邻接矩阵传播
                    x = matmul(A_di_t, x)  # A_di_t 表示转置有向邻接矩阵
                    list_adj.append(x)  # 将传播后的特征加入 list_adj

            # 打印生成的 list_adj 长度
            out, out_AUC = model(x, A, A_di, A_di_t, list_adj, device, st, end, edge_weight=None) #out 是对数化的概率分布，out_auc是softmax概率分布
        elif self.model_param["model"] == 'mgc':
            out = model(x)
        elif self.model_param["model"] == 'dirgnn':
            out = model(x,edge_index)
        elif self.model_param["model"] == 'dgcn':
            out = model(x, self.dataset.adj)
        elif self.model_param["model"] == 'magnet':
            out = model(self.model_param["X_real"], self.model_param["X_imag"])
        elif self.model_param["model"] == 'digcn':
            edge_weight = train_dataset["edge_weight"].to(device)
            out = model(x,edge_index,edge_weight)
        elif self.model_param["model"] == 'dhypr':
            labels = train_dataset["labels"].to(device).long()  # 确保 labels 是 Long 类型
            out = model(x, edge_index)
        elif self.model_param["model"] == 'pace_vae':
            out = model(x,edge_index, idx_bool, idx, k=1)
        else:
            out = model(x,edge_index)    
#       # loss = F.nll_loss(out, train_dataset["labels"][st:end])
#         loss = self.loss_func(out[train_dataset["index"]-1], train_dataset["labels"].to(device).long()) # [batch_size, num_classes]
        # # 打印 out 和 labels 的形状
        # self.logger.info(f"Output shape: {out.shape}")
        # self.logger.info(f"Labels shape: {train_dataset['labels'].shape}")

        # 确保索引合法
        indices = train_dataset["index"] - 1
        # self.logger.info(f"indices: {indices}")

        # 计算损失
        loss = self.loss_func(out[indices], train_dataset["labels"].to(device).long()) # [batch_size, num_classes]
        loss.backward()
        optimizer.step()

        # 计算预测结果
        preds = out[self.train_idx].argmax(dim=-1)
# correct = (preds == data_batch.y).sum().item()
# correct = (preds == data_batch.y).sum().item()
        correct = accuracy(preds, train_dataset["labels"].to(device))
        
        return loss, correct

    @torch.no_grad()
    def eval_epoch(self, model, eval_dataset, idx_bool, device):
        """
        单个 epoch 的评估过程。
        返回该 epoch 在验证/测试集上的平均 loss 和 acc。
        """
        model.eval()
        total_loss = 0.0
        total_correct = 0
        total_examples = 0
        
        
        x = eval_dataset["features"].to(device)
        edge_index = eval_dataset["edge_index"].to(device)
        idx = idx_bool.clone().detach()
        num_nodes = eval_dataset["features"].shape[0]
        row = edge_index[0]
        col = edge_index[1]
        valid_mask = (row < num_nodes) & (col < num_nodes)
        row = row[valid_mask]
        col = col[valid_mask]
        
        A = eval_dataset["adj"]
        A_di = SparseTensor(row=row, col=col,
                         sparse_sizes=(num_nodes, num_nodes)
                        )
        A_di_t = A_di.t()  # 转置有向邻接矩阵
       # list_adj = x[self.test_bool]
        st = self.valid_idx[0]
        end = self.valid_idx[-1]+1
        
        if self.model_param["model"] == 'digae':
            out = model(x, edge_index) # 在这里调用了模型的前向传播接口
        elif self.model_param["model"] in ['adpa', 'lightdic']:
            out = model(idx, device)
        elif self.model_param["model"] == 'a2dug':
            # 假设 A 是 csc_matrix 格式
            A = csr_matrix(A)

            # 将 scipy 的稀疏矩阵转换为 torch_sparse 的 SparseTensor
            row = torch.tensor(A.tocoo().row, dtype=torch.long)
            col = torch.tensor(A.tocoo().col, dtype=torch.long)
            value = torch.tensor(A.tocoo().data, dtype=torch.float)

            # 构造 SparseTensor
            A= SparseTensor(row=row, col=col, value=value, sparse_sizes=(A.shape[0], A.shape[1])).to(device)
            
            list_adj = []
            # 获取模型的配置参数
            num_layers = self.model_param["num_layers"]
            wo_undirected = self.model_param.get("wo_undirected", False)
            wo_directed = self.model_param.get("wo_directed", False)
            wo_transpose = self.model_param.get("wo_transpose", False)
            
            # 添加初始特征到 list_adj
            list_adj.append(x)
            

            for layer in range(num_layers*2):  # 从第 1 层开始传播
                #if not wo_undirected:
                    # 使用无向邻接矩阵传播
                    x = matmul(A + A.t(), x)  # A + A.T 表示无向邻接矩阵
                    list_adj.append(x)  # 将传播后的特征加入 list_adj
                
                #if not wo_directed:
                    # 使用有向邻接矩阵传播
                    x = matmul(A_di, x)  # A_di 表示有向邻接矩阵
                    list_adj.append(x)  # 将传播后的特征加入 list_adj
                
                #if not wo_transpose:
                    # 使用转置有向邻接矩阵传播
                    x = matmul(A_di_t, x)  # A_di_t 表示转置有向邻接矩阵
                    list_adj.append(x)  # 将传播后的特征加入 list_adj

            # 打印生成的 list_adj 长度

            out, out_AUC = model(x, A, A_di, A_di_t, list_adj, device, st, end, edge_weight=None) #out 是对数化的概率分布，out_auc是softmax概率分布
        elif self.model_param["model"] == 'mgc':
            out = model(x)
        elif self.model_param["model"] == 'dirgnn':
            out = model(x,edge_index)
        elif self.model_param["model"] == 'dgcn':
            out = model(x, self.dataset.adj)
        elif self.model_param["model"] == 'dhypr':
            labels = eval_dataset["labels"].to(device).long()  # 确保 labels 是 Long 类型
            out = model(x,edge_index)
        # elif self.model_param["model"] == 'magnet':
        #     out = model(self.model_param["X_real"], self.model_param["X_imag"])
        elif self.model_param["model"] == 'digcn':
            edge_weight = eval_dataset["edge_weight"].to(device)
            out = model(x,edge_index,edge_weight)
        elif self.model_param["model"] == 'pace_vae':
            out = model(x,edge_index, idx_bool,idx, k=1)
        else:
            out = model(x,edge_index)
        loss = self.loss_func(out[eval_dataset["index"]-len(self.train_idx)], eval_dataset["labels"].to(device))

        preds = out[eval_dataset["index"]-len(self.train_idx)].argmax(dim=-1)
        # correct = (preds == data_batch.y).sum().item()
        correct = accuracy(preds, eval_dataset["labels"].to(device))

        # total_loss += loss.item() * data_batch.num_graphs
        # total_correct += correct
        # total_examples += data_batch.num_graphs

        # avg_loss = (total_loss / total_examples)
        # avg_acc = (total_correct / total_examples)*100.0

        return loss, correct
    
    #测试评估的部分
    @torch.no_grad()
    def test_epoch(self, model, test_dataset, idx_bool, device):
        """
        单个 epoch 的评估过程。
        返回该 epoch 在验证/测试集上的平均 loss 和 acc。
        """
        model.eval()
        total_loss = 0.0
        total_correct = 0
        total_examples = 0
        
        
        x = test_dataset["features"].to(device)
        edge_index = test_dataset["edge_index"].to(device)
        idx = idx_bool.clone().detach()
        num_nodes = test_dataset["features"].shape[0]
        row = edge_index[0]
        col = edge_index[1]
        valid_mask = (row < num_nodes) & (col < num_nodes)
        row = row[valid_mask]
        col = col[valid_mask]
        
        A = test_dataset["adj"]
        A_di = SparseTensor(row=row, col=col,
                         sparse_sizes=(num_nodes, num_nodes)
                        )
        A_di_t = A_di.t()  # 转置有向邻接矩阵
       # list_adj = x[self.test_bool]
        st = self.test_idx[0]
        end = self.test_idx[-1]+1
        
        if self.model_param["model"] == 'digae':
            out = model(x, edge_index) # 在这里调用了模型的前向传播接口
        elif self.model_param["model"] in ['adpa', 'lightdic']:
            out = model(idx, device)
        elif self.model_param["model"] == 'a2dug':
            # 假设 A 是 csc_matrix 格式
            A = csr_matrix(A)

            # 将 scipy 的稀疏矩阵转换为 torch_sparse 的 SparseTensor
            row = torch.tensor(A.tocoo().row, dtype=torch.long)
            col = torch.tensor(A.tocoo().col, dtype=torch.long)
            value = torch.tensor(A.tocoo().data, dtype=torch.float)

            # 构造 SparseTensor
            A= SparseTensor(row=row, col=col, value=value, sparse_sizes=(A.shape[0], A.shape[1])).to(device)
            
            list_adj = []
            # 获取模型的配置参数
            num_layers = self.model_param["num_layers"]
            wo_undirected = self.model_param.get("wo_undirected", False)
            wo_directed = self.model_param.get("wo_directed", False)
            wo_transpose = self.model_param.get("wo_transpose", False)
            
            # 添加初始特征到 list_adj
            list_adj.append(x)
            

            for layer in range(num_layers*2):  # 从第 1 层开始传播
                #if not wo_undirected:
                    # 使用无向邻接矩阵传播
                    x = matmul(A + A.t(), x)  # A + A.T 表示无向邻接矩阵
                    list_adj.append(x)  # 将传播后的特征加入 list_adj
                
                #if not wo_directed:
                    # 使用有向邻接矩阵传播
                    x = matmul(A_di, x)  # A_di 表示有向邻接矩阵
                    list_adj.append(x)  # 将传播后的特征加入 list_adj
                
                #if not wo_transpose:
                    # 使用转置有向邻接矩阵传播
                    x = matmul(A_di_t, x)  # A_di_t 表示转置有向邻接矩阵
                    list_adj.append(x)  # 将传播后的特征加入 list_adj

            # 打印生成的 list_adj 长度

            out, out_AUC = model(x, A, A_di, A_di_t, list_adj, device, st, end, edge_weight=None) #out 是对数化的概率分布，out_auc是softmax概率分布
        elif self.model_param["model"] == 'mgc':
            out = model(x)
        elif self.model_param["model"] == 'dirgnn':
            out = model(x,edge_index)
        elif self.model_param["model"] == 'dgcn':
            out = model(x, self.dataset.adj)
        elif self.model_param["model"] == 'dhypr':
            labels = test_dataset["labels"].to(device).long()  # 确保 labels 是 Long 类型
            out = model(x,edge_index)
        elif self.model_param["model"] == 'magnet':
            out = model(self.model_param["X_real"], self.model_param["X_imag"])
        elif self.model_param["model"] == 'digcn':
            edge_weight = test_dataset["edge_weight"].to(device)
            out = model(x,edge_index,edge_weight)
        else:
            out = model(x,edge_index)
        loss = self.loss_func(out[test_dataset["index"]-len(self.train_idx)-len(self.valid_idx)], test_dataset["labels"].to(device).long())

        preds = out[test_dataset["index"]-len(self.train_idx)-len(self.valid_idx)].argmax(dim=-1)
        # correct = (preds == data_batch.y).sum().item()
        correct = accuracy(preds, test_dataset["labels"].to(device))

        # total_loss += loss.item() * data_batch.num_graphs
        # total_correct += correct
        # total_examples += data_batch.num_graphs

        # avg_loss = (total_loss / total_examples)
        # avg_acc = (total_correct / total_examples)*100.0

        return loss, correct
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
