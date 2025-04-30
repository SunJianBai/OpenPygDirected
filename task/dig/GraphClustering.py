from datetime import datetime
import time
import os
import os.path as osp
from typing import Union

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch_sparse import SparseTensor

from config.Config import BaseConfig
from task.Basetask import BaseTask
from model import get_model
from task.utils.comparison import Cluster
from task.utils.metric import Prob_Imbalance_Loss, clustering_evaluation, get_imbalance_distribution_and_flow
from task.utils.utils import meta_graph_generation, scipy_sparse_to_torch_sparse
from utils.deterministic import seed_everything

class GraphClustering(BaseTask):
    def __init__(self, logger, dataset, config_parameter: Union[BaseConfig, dict]) -> None:
        super().__init__(logger, dataset, config_parameter)
        seed_everything(self.task_param["seed"]) if "seed" in self.task_param else None # task_param、model_param、data_param均自父类BaseTask继承而来
        self.train_idx, self.valid_idx, self.test_idx = self.dataset.train_index, self.dataset.valid_index, self.dataset.test_index
        self._init_data()
        # 给定train、valid、test的索引长度
        train_len = len(self.train_idx)  # 训练集的长度
        valid_len = len(self.valid_idx)   # 验证集的长度
        test_len = len(self.test_idx)   # 测试集的长度
        total_len = train_len + valid_len + test_len  # 总长度
        
        # 
        self.train_mask = np.zeros(total_len, dtype=bool)
        self.val_mask = np.zeros(total_len, dtype=bool)
        self.test_mask = np.zeros(total_len, dtype=bool)
        # 获取数据集的划分
        self.train_mask[self.train_idx] = True
        self.val_mask[self.valid_idx] = True
        self.test_mask[self.test_idx] = True

        self.train_dataset = self.dataset[self.train_idx]  # 字典形式
        self.valid_dataset = self.dataset[self.valid_idx]
        self.test_dataset = self.dataset[self.test_idx]
        
        #下游任务支持的模型
        typical_GNN_names = ['DIGRAC', 'DiGCN', 'DGCN', 'MagNet']
        
        # 从配置中读取模型参数
        self.hidden    = self.model_param["hidden_dim"]
        self.nclass    = self.model_param["model_output_dim"]
        self.hop       = self.model_param["hop"]
        self.tau       = self.model_param["tau"]
        self.dropout   = self.model_param["dropout"]
        
        self.splits = self.task_param['num_trials']
        self.ce_coeff = self.task_param["ce_coeff"]
        self.imbalance_coeff = self.task_param["imbalance_coeff"]
        self.report_normalizations = self.task_param["report_normalizations"]
        self.report_thresholds = self.task_param["report_thresholds"]
        self.device = self.task_param["device"]
        self.pretrain_epochs = self.task_param["pretrain_epochs"]
        self.epochs = self.task_param["epochs"]
        self.early_stopping = self.task_param["early_stopping"]
        
        #self.label=None
        #dataset包含的键：(row, col, edge_weight, edge_index, nb_nodes, nb_classes, features, labels, onehot_labels, adj)
        #self.A, self.label = extract_network(self.dataset['adj'], self.label)
        self.A = self.dataset.adj
        self.label = self.dataset.labels
        # 修复索引错误，确保 self.label 是一维张量
        if self.label.dim() > 1:
            self.label = self.label.squeeze()
        self.features = self.dataset.features
        self.features = torch.FloatTensor(self.features).to(self.task_param["device"])
        self.N = self.A.shape[0]
        self.A_torch = scipy_sparse_to_torch_sparse(self.A).to(self.device)
        self.nfeat = self.features.shape[1]
        if self.label is None:
            self.label = -np.ones(self.A.shape[0])
            assert self.ce_coeff == 0, 'Cannot conduct supervised training without label!'
        self.label = torch.LongTensor(self.label).to(self.task_param["device"])
        self.num_clusters = self.K
        self.c =  Cluster(self.A, int(self.num_clusters))
        
        # 使用 DIGRAC 模型，参数从配置文件 config_example_digrac.py 中读取
        self.model = get_model(self.model_param["model"], self.model_param)
        self.model = self.model.to(self.task_param["device"])
        
        if self.task_param['optimizer'] == 'Adam':
            self.optimizer = torch.optim.Adam(self.model.parameters(),
                                    lr=self.task_param["lr"],
                                    weight_decay=self.task_param["weight_decay"])
        elif self.task_param['optimizer'] == 'SGD':
            self.optimizer = torch.optim.SGD(self.model.parameters(),
                                    lr=self.task_param["lr"],
                                    weight_decay=self.task_param["weight_decay"])
        
        if self.test_mask is not None and self.test_mask.ndim == 1:
            self.train_mask = np.repeat(
                self.train_mask[:, np.newaxis], self.splits, 1)
            self.val_mask = np.repeat(
                self.val_mask[:, np.newaxis], self.splits, 1)
            self.test_mask = np.repeat(
                self.test_mask[:, np.newaxis], self.splits, 1)
            

        
    def _init_data(self):
        if self.data_param['data_name'] == 'DSBM':
        # calculate the meta-graph adjacency matrix F and the one to generate data: F_data
            self.F = meta_graph_generation(self.F_style, self.K, self.eta, self.ambient, 0)
            self.F_data = meta_graph_generation(self.F_style, self.K, self.eta, self.ambient, self.fill_val)
            default_name_base = self.F_style+ '_' + self.sp_style
            default_name_base += 'p' + str(int(100*self.p)) + 'K' + str(self.K) + 'N' + str(self.N) + 'size_r' + str(int(100*self.size_ratio))
            default_name_base += 'eta' + str(int(100*self.eta)) + 'ambient' + str(self.ambient)

        elif self.data_param['data_name']  == 'blog':
            self.F = 1
            self.K = 2
        elif self.data_param['data_name']  == 'telegram':
            self.F = 5
            self.K = 4
        elif self.data_param['data_name']  == 'migration':
            self.F = 9
            self.K = 10
        elif self.data_param['data_name']  == 'wikitalk':
            self.F = 10
            self.K = 10
        elif self.data_param['data_name'] .lower() == 'lead_lag':
            self.K = 10
            self.F = 3

    def run(self):
        # 调用抽取后的训练函数
        self.train_model()

    def train_model(self):
        #################################
        # training and evaluation
        #################################
        if self.ce_coeff + self.imbalance_coeff == 0:
            raise ValueError('Incorrect loss combination!')

        # (the last two dimensions) rows: test, val, all; cols: ARI, NMI, accuracy, directed modularity
        res_full = np.zeros([self.splits, 3, 4])
        res_full[:] = np.nan
        res_full_latest = res_full.copy()
        CI_full = np.zeros([self.splits, len(
            self.report_normalizations)*len(self.report_thresholds)])
        CI_full_latest = CI_full.copy()
        labels_distribution_full = np.zeros(
            [self.splits, self.num_clusters])
        labels_distribution_full_latest = labels_distribution_full.copy()
        flow_mat_full = np.zeros(
            [self.splits, self.num_clusters, self.num_clusters])
        flow_mat_full_latest = flow_mat_full.copy()
        pairwise_imbalance_array_full = np.zeros(
            [self.splits, len(self.report_normalizations), int(self.num_clusters*(self.num_clusters-1)/2)]
        )
        pairwise_imbalance_array_full_latest = pairwise_imbalance_array_full.copy()
        
        criterion = torch.nn.NLLLoss()
        
        A = scipy_sparse_to_torch_sparse(self.A).to(self.device)
   
        edge_index = torch.LongTensor(self.A.nonzero()).to(self.device)
        edge_weights = torch.FloatTensor(self.A.data).to(self.device)

        for split in range(self.splits):
            if self.test_mask is not None:
                train_index = self.train_mask[:, split]
                val_index = self.val_mask[:, split]
                test_index = self.test_mask[:, split]
                if self.task_param['AllTrain']:
                    # to use all nodes
                    train_index[:] = True
                    val_index[:] = True
                    test_index[:] = True
                train_A = scipy_sparse_to_torch_sparse(self.A[train_index][:, train_index]).to(self.device)
                val_A = scipy_sparse_to_torch_sparse(self.A[val_index][:, val_index]).to(self.device)
                test_A = scipy_sparse_to_torch_sparse(self.A[test_index][:, test_index]).to(self.device)
            else:
                train_index = np.ones(self.N, dtype=bool)
                val_index = train_index
                test_index = train_index
                train_A = scipy_sparse_to_torch_sparse(self.A).to(self.device)
                val_A = train_A
                test_A = train_A
            #################################
            # Train/Validation/Test
            #################################
            best_val_loss = 1000.0
            early_stopping = 0
            imbalance_loss_func = Prob_Imbalance_Loss(self.F)
            imbalance_loss_pretrain = Prob_Imbalance_Loss(3)
            threshold = self.report_thresholds
            normalization = self.report_normalizations

            for epoch in range(self.task_param["epochs"]):
                start_time = time.time()
                ####################
                # Train
                ####################
                self.model.train()
                log_prob = self.model(self.features, edge_index, edge_weights)
                prob = torch.exp(log_prob)
                    
                if self.ce_coeff > 0:
                    # 修复 NLLLoss 调用方式
                    train_loss_CE = criterion(log_prob[train_index], self.label[train_index])
                else:
                    train_loss_CE = torch.ones(1, requires_grad=True).to(self.task_param["device"])
                
                if self.ce_coeff > 0:
                    if epoch < self.pretrain_epochs and threshold == 'std':
                        train_loss_imbalance = imbalance_loss_pretrain(prob[train_index], train_A, self.num_clusters, normalization, 'sort')
                    else:
                        train_loss_imbalance = imbalance_loss_func(prob[train_index], train_A, self.num_clusters, normalization, threshold)
                else:
                    train_loss_imbalance = torch.ones(1, requires_grad=True).to(self.device)

                train_loss = self.ce_coeff * train_loss_CE + self.imbalance_coeff * train_loss_imbalance

                self.optimizer.zero_grad()
                try:
                    train_loss.backward()
                except RuntimeError:
                    self.logger.info('{} trial {} RuntimeError!'.format(self.model_name, split))
                    break
                self.optimizer.step()
                ####################
                # Validation
                ####################
                self.model.eval()

                log_prob = self.model(self.features, edge_index, edge_weights)
                prob = torch.exp(log_prob)

                if self.ce_coeff > 0:
                    # 修复 criterion 调用方式
                    val_loss_CE = criterion(log_prob[val_index], self.label[val_index])
                    test_loss_CE = criterion(log_prob[test_index], self.label[test_index])
                    all_loss_CE = criterion(log_prob, self.label)
                else:
                    val_loss_CE = torch.ones(1, requires_grad=True).to(self.device)
                    test_loss_CE = val_loss_CE
                    all_loss_CE = val_loss_CE

                if self.imbalance_coeff > 0:
                    val_loss_imbalance = imbalance_loss_func(prob[val_index], val_A, self.num_clusters, normalization, threshold)
                    test_loss_imbalance = imbalance_loss_func(prob[test_index], test_A, self.num_clusters, normalization, threshold)
                    all_loss_imbalance = imbalance_loss_func(prob, self.A_torch, self.num_clusters, normalization, threshold)
                else:
                    val_loss_imbalance = torch.ones(1, requires_grad=True).to(self.device)
                    test_loss_imbalance = val_loss_imbalance
                    all_loss_imbalance = val_loss_imbalance

                val_loss = self.ce_coeff * val_loss_CE + self.imbalance_coeff * val_loss_imbalance

                self.logger.info("Epoch: {:03d}, Train_loss:{:.6f}, imbalance loss: {:.6f}, CE loss: {:.6f}, val loss: {:.6f}, imbalance loss: {:.6f}, CE loss: {:.6f} , time: {:.4f}s".format(
                    epoch + 1,
                    train_loss.detach().item(),
                    train_loss_imbalance.detach().item(),
                    train_loss_CE.detach().item(),
                    val_loss.detach().item(),
                    val_loss_imbalance.detach().item(),
                    val_loss_CE.detach().item(),
                    time.time() - start_time
                ))
                
            ####################
            # Testing
            ####################
            self.model.eval()

            log_prob = self.model(self.features, edge_index, edge_weights)
            prob = torch.exp(log_prob)
                
            if self.ce_coeff > 0:
                val_loss_CE = criterion(log_prob[val_index], self.label[val_index])
                test_loss_CE = criterion(log_prob[test_index], self.label[test_index])
                all_loss_CE = criterion(log_prob, self.label)
            else:
                val_loss_CE = torch.ones(1, requires_grad=True).to(self.device)
                test_loss_CE = val_loss_CE
                all_loss_CE = val_loss_CE
            
            if self.imbalance_coeff > 0:
                val_loss_imbalance = imbalance_loss_func(prob[val_index], val_A, self.num_clusters, normalization, threshold)
                test_loss_imbalance = imbalance_loss_func(prob[test_index], test_A, self.num_clusters, normalization, threshold)
                all_loss_imbalance = imbalance_loss_func(prob, self.A_torch, self.num_clusters, normalization, threshold)
            else:
                val_loss_imbalance = torch.ones(1, requires_grad=True).to(self.device)
                test_loss_imbalance = val_loss_imbalance
                all_loss_imbalance = val_loss_imbalance

            val_loss = self.ce_coeff * val_loss_CE + self.imbalance_coeff * val_loss_imbalance
            test_loss = self.ce_coeff * test_loss_CE + self.imbalance_coeff * test_loss_imbalance
            all_loss = self.ce_coeff * all_loss_CE + self.imbalance_coeff * all_loss_imbalance

            self.logger.info('Final results' )
            self.logger.info('Best val loss: ,{:.3f}, test loss: ,{:.3f}, all loss: ,{:.3f},'.format(val_loss.detach().item(), test_loss.detach().item(), all_loss.detach().item()))
            
            
            prob_np = prob.detach().to('cpu')
            pred_label = np.argmax(prob_np, axis = 1)


            val_dir_mod, val_ARI, val_NMI, val_acc = clustering_evaluation(self.A[val_index][:,val_index],
                pred_label.view(-1).to('cpu')[val_index], self.label.view(-1).to('cpu')[val_index])
            test_dir_mod, test_ARI, test_NMI, test_acc = clustering_evaluation(self.A[test_index][:,test_index],
                pred_label.view(-1).to('cpu')[test_index], self.label.view(-1).to('cpu')[test_index])
            all_dir_mod, all_ARI, all_NMI, all_acc = clustering_evaluation(self.A,
                pred_label.view(-1).to('cpu'), self.label.view(-1).to('cpu'))
            imbalance_list, labels_distribution, flow_mat, pairwise_imbalance_array = get_imbalance_distribution_and_flow(pred_label.view(-1).to('cpu'),
                                                                                                self.num_clusters, self.A, self.F, self.report_normalizations, self.report_thresholds)
            CI_full[split] = imbalance_list
            labels_distribution_full[split] = labels_distribution
            flow_mat_full[split] = flow_mat
            pairwise_imbalance_array_full[split] = pairwise_imbalance_array
            
            self.logger.info('best imbalance values, {}'.format(imbalance_list))
            self.logger.info('labels distribution is,{}'.format(labels_distribution))
            self.logger.info('Predicted meta-graph flow matrix is {}'.format(flow_mat))
            self.logger.info('val_ARI:, '+str(np.round(val_ARI, 3))+' ,test_ARI: ,'+str(np.round(test_ARI, 3))+' ,all_ARI: ,' + \
                str(np.round(all_ARI, 3)))
            
            
            # latest
            self.model.eval()
            preds = self.model(self.features, edge_index, edge_weights)
            pred_label = preds.max(dim=1)[1]

            val_dir_mod_latest, val_ARI_latest, val_NMI_latest, val_acc_latest = clustering_evaluation(self.A[val_index][:,val_index],
                pred_label.view(-1).to('cpu')[val_index], self.label.view(-1).to('cpu')[val_index])
            test_dir_mod_latest, test_ARI_latest, test_NMI_latest, test_acc_latest = clustering_evaluation(self.A[test_index][:,test_index],
                pred_label.view(-1).to('cpu')[test_index], self.label.view(-1).to('cpu')[test_index])
            all_dir_mod_latest, all_ARI_latest, all_NMI_latest, all_acc_latest = clustering_evaluation(self.A,
                pred_label.view(-1).to('cpu'), self.label.view(-1).to('cpu'))
            imbalance_list, labels_distribution, flow_mat, pairwise_imbalance_array = get_imbalance_distribution_and_flow(pred_label.view(-1).to('cpu'),
                                                                                                self.num_clusters, A, self.args.F, self.args.report_normalizations, self.args.report_thresholds)
            CI_full_latest[split] = imbalance_list
            labels_distribution_full_latest[split] = labels_distribution
            flow_mat_full_latest[split] = flow_mat
            pairwise_imbalance_array_full_latest[split] = pairwise_imbalance_array
            
            
            self.logger.info('latest imbalance values, {}'.format(imbalance_list))
            self.logger.info('labels distribution is,{}'.format(labels_distribution))
            self.logger.info('Predicted meta-graph flow matrix is {}'.format(flow_mat))
            ####################
            # Save testing results
            ####################
            self.logger.info('val_ARI:, '+str(np.round(val_ARI, 3))+' ,test_ARI: ,'+str(np.round(test_ARI, 3))+' ,val_ARI_latest: ,'+str(
                np.round(val_ARI_latest, 3))+' ,test_ARI_latest: ,'+str(np.round(test_ARI_latest, 3) + ' ,all_ARI: ,' + \
                str(np.round(all_ARI, 3))+', all_ARI_latest: ,' + \
                str(np.round(all_ARI_latest, 3)))
                )
            self.logger.info('val_acc:, '+str(np.round(val_acc, 3))+' ,test_acc: ,'+str(np.round(test_acc, 3))+' ,val_acc_latest: ,'+str(
                np.round(val_acc_latest, 3))+' ,test_acc_latest: ,'+str(np.round(test_acc_latest, 3)) + ' ,all_acc: ,' + \
                str(np.round(all_acc, 3))+', all_acc_latest: ,' + \
                str(np.round(all_acc_latest, 3)))

            
            
            res_full[split] = [[val_ARI, val_NMI, val_acc, val_dir_mod],
            [test_ARI, test_NMI, test_acc, test_dir_mod],
            [all_ARI, all_NMI, all_acc, all_dir_mod]]
            res_full_latest[split] = [[val_ARI_latest, val_NMI_latest, val_acc_latest, val_dir_mod_latest],
            [test_ARI_latest, test_NMI_latest, test_acc_latest, test_dir_mod_latest],
            [all_ARI_latest, all_NMI_latest, all_acc_latest, all_dir_mod_latest]]

            torch.cuda.empty_cache()
            results = (res_full, res_full_latest)
            imbalance = (CI_full, CI_full_latest)
            labels_distributions = (labels_distribution_full,
                                    labels_distribution_full_latest)
            flow_matrices = (flow_mat_full, flow_mat_full_latest)
            pairwise_imbalance = (pairwise_imbalance_array_full, pairwise_imbalance_array_full_latest)
        return results, imbalance, labels_distributions, flow_matrices, pairwise_imbalance

    def runs_norm(self):
        import numpy as np
        seeds = self.config["task_param"].get("seeds", [])
        if not seeds:
            self.logger.info("[runs_norm] 未在 task_param 中找到 'seeds' 列表。")
            return
        test_acc_list = []
        original_seed = self.config["task_param"].get("seed", None)
        for seed in seeds:
            self.logger.info(f"[runs_norm] 使用随机种子 {seed} 进行训练...")
            self.config["task_param"]["seed"] = seed
            best_metrics = self.run()
            test_acc_list.append(best_metrics["test_ari"])
        if original_seed is not None:
            self.config["task_param"]["seed"] = original_seed
        test_acc_array = np.array(test_acc_list)
        mean_acc = test_acc_array.mean()
        std_acc  = test_acc_array.std()
        self.logger.info(f"Seeds: {seeds}")
        self.logger.info(f"Test Acc List: {test_acc_list}")
        self.logger.info(f"Mean Test Acc: {mean_acc:.4f}")
        self.logger.info(f"Std Test Acc: {std_acc:.4f}")