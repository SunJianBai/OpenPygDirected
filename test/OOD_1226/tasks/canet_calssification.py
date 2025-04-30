import time
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader
from models.utils import scipy_sparse_mat_to_torch_sparse_tensor
from tasks.base_task import BaseTask
from tasks.utils import accuracy, node_cls_train, node_cls_mini_batch_train, node_cls_evaluate, node_cls_mini_batch_evaluate, ood_node_cls_train
from tasks.empirical import map_empirical, dirw_empirical
import scipy.sparse as sp
import numpy as np

class CaNetClassification(BaseTask):
    def __init__(self, logger, data_name, dataset, model, normalize_times, lr, weight_decay, epochs, early_stop, device, walk_times,
                 loss_fn=nn.CrossEntropyLoss(), train_batch_size=None, eval_batch_size=None, loss_weight=None):
        super(CaNetClassification, self).__init__()
        self.logger = logger
        self.normalize_times = normalize_times
        self.normalize_record = {"val_acc": [], "test_acc": []}

        self.dataset = dataset
        self.labels = self.dataset.y
        self.walk_times = walk_times
        self.model_zoo = model
        self.model = model.model_init()
        self.optimizer = Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.epochs = epochs
        self.early_stop = early_stop
        self.loss_fn = loss_fn
        self.device = device
        self.loss_weight = loss_weight
        self.data_name = data_name
        self.display_step = 1
        if self.data_name in ('elliptic', 'twitch'):
            self.criterion = nn.BCEWithLogitsLoss(reduction='mean')
        else:
            self.criterion = nn.CrossEntropyLoss(reduction='mean')

        self.mini_batch = False
        if train_batch_size is not None:
            self.mini_batch = True
            logger.info(f"Mini-batch training size: {train_batch_size}, eval and test size: {eval_batch_size}")
            self.train_loader = DataLoader(
                self.dataset.train_idx, batch_size=train_batch_size, shuffle=True, drop_last=False)
            self.val_loader = DataLoader(
                self.dataset.val_idx, batch_size=eval_batch_size, shuffle=False, drop_last=False)
            self.test_loader = DataLoader(
                self.dataset.test_idx, batch_size=eval_batch_size, shuffle=False, drop_last=False)
            self.all_eval_loader = DataLoader(
                range(self.dataset.num_node), batch_size=eval_batch_size, shuffle=False, drop_last=False)

        total_epochs_time = []
        two_hundred_epoch_time = []
        total_time = []
        for i in range(self.normalize_times):
            begin_t = time.time()
            if i == 0:
                normalize_times_st = time.time()
            else: 
                self.model = self.model_zoo.model_init()
                self.optimizer = Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
            self.acc, epochs_time = self.execute()
            total_epochs_time += epochs_time
            two_hundred_epoch_time.append(np.mean(epochs_time) * 200)
            total_time.append(time.time() - begin_t)
        
        if self.normalize_times > 1:
            logger.info("Optimization Finished!")
            logger.info("Total training time is: {:.4f}s".format(time.time() - normalize_times_st))      
            logger.info("Mean Val ± Std Val: {}±{}, Mean Test ± Std Test: {}±{}".format(
                round(np.mean(self.normalize_record["val_acc"]), 2),
                round(np.std(self.normalize_record["val_acc"], ddof=1), 2),
                round(np.mean(self.normalize_record["test_acc"]), 2),
                round(np.std(self.normalize_record["test_acc"], ddof=1), 2)))
            logger.info("Mean Epoch ± Std Epoch: {:.4f}s±{:.4f}s, Mean 200 Epoch ± Std Epoch: {:.4f}s±{:.4f}s, Mean Total ± Std Total: {:.4f}s±{:.4f}s".format(
                np.mean(total_epochs_time), np.std(total_epochs_time),
                np.mean(two_hundred_epoch_time), np.std(two_hundred_epoch_time),
                np.mean(total_time), np.std(total_time)))
            self.acc = np.mean(self.normalize_record["test_acc"])

    @torch.no_grad()
    def evaluate_full(self, model, dataset, eval_func):
        model.eval()

        train_idx, valid_idx, test_idx = dataset.train_idx, dataset.val_idx, dataset.test_idx
        y = dataset.y.cpu()
        out = model(dataset.x, dataset.adj).cpu()

        train_acc = eval_func(y[train_idx], out[train_idx])
        valid_acc = eval_func(y[valid_idx], out[valid_idx])
        test_acc = eval_func(y[test_idx], out[test_idx])
    
        result = [train_acc, valid_acc, test_acc]

        return result
    
    def eval_acc(self, y_true, y_pred):
        acc_list = []
        y_true = y_true.argmax(dim=-1, keepdim=True).detach().cpu().numpy()
        y_pred = y_pred.argmax(dim=-1, keepdim=True).detach().cpu().numpy()
        #print(y_true)
        #print(y_pred)
        for i in range(y_true.shape[1]):
            is_labeled = y_true[:, i] == y_true[:, i]
            correct = y_true[is_labeled, i] == y_pred[is_labeled, i]
            acc_list.append(float(np.sum(correct))/len(correct))

        return sum(acc_list)/len(acc_list)
    def execute(self):
        pre_time_st = time.time()
        #self.model.preprocess(self.dataset.adj, self.dataset.x)
        pre_time_ed = time.time()

        #if self.normalize_times == 1:
        #    self.logger.info(f"Preprocessing done in {(pre_time_ed - pre_time_st):.4f}s")

        self.model = self.model.to(self.device)
        self.labels = self.labels.to(self.device)
        
        best_val = 0.
        best_test = 0.
        stop = 0
        time_list = []

        t_total = time.time()
        self.model.reset_parameters()
        optimizer = self.optimizer
        best_val = float('-inf')
        
        #if not isinstance(self.dataset.adj, sp.csr_matrix): 
        #    raise TypeError("The adjacency matrix must be a scipy csr sparse matrix!")
        
        #unique_rows, rows_idx = np.unique(self.dataset.adj.nonzero()[0], return_inverse=True)
        #unique_cols, cols_idx = np.unique(self.dataset.adj.nonzero()[1], return_inverse=True)
        row_index = self.dataset.adj.nonzero()[0]
        col_index = self.dataset.adj.nonzero()[1]
        
        #  生成边缘索引
        self.dataset.adj = np.vstack((row_index, col_index))
        
        #print(edge_index)
        self.dataset.y = torch.Tensor(self.dataset.y)
        self.dataset.y = F.one_hot(self.dataset.y, num_classes=max(self.dataset.y)+1).float()
        self.dataset.x, self.dataset.adj = \
            torch.FloatTensor(self.dataset.x), torch.Tensor(self.dataset.adj).long()

        self.dataset.x, self.dataset.y, self.dataset.adj = \
            self.dataset.x.to(self.device), self.dataset.y.to(self.device), self.dataset.adj.to(self.device)
            
        #self.dataset.adj = edge_index

        tr_acc, val_acc = [], []
        
        for epoch in range(self.epochs):
            self.model.train()
            optimizer.zero_grad()
            loss = self.model.loss_compute(self.dataset, self.criterion)
            loss.backward()
            optimizer.step()
            result = self.evaluate_full(self.model, self.dataset, self.eval_acc)

            tr_acc.append(result[0])
            val_acc.append(result[2])

            if epoch % self.display_step == 0:
                m = f'Epoch: {epoch:02d}, Loss: {loss:.4f}, Train: {100 * result[0]:.2f}%, Valid: {100 * result[1]:.2f}%, Test In: {100 * result[2]:.2f}% '
                for i in range(len(result)-3):
                    m += f'Test OOD{i+1}: {100 * result[i+3]:.2f}% '
                print(m)

            if result[1] > best_val:
                best_val = result[1]
                best_test = result[2]

        if self.normalize_times == 1:
            self.logger.info("Optimization Finished!")
            self.logger.info("Total training time is: {:.4f}s".format(time.time() - t_total))
            self.logger.info(f'Best val: {100*best_val:.2f}%, best test: {100*best_test:.2f}%')

        self.normalize_record["val_acc"].append(best_val)
        self.normalize_record["test_acc"].append(best_test)

        return best_test, time_list

    def postprocess(self):
        self.model.eval()
        if self.model.post_graph_op is not None:
            if self.mini_batch is False:
                outputs = self.model.model_forward(range(self.dataset.num_node), self.device)
            else:
                outputs = None
                for batch in self.all_eval_loader:
                    output = self.model.model_forward(batch, self.device)
                    output = F.softmax(output, dim=1)
                    output = output.cpu().detach().numpy()
                    if outputs is None:
                        outputs = output
                    else:
                        outputs = np.vstack((outputs, output))
            final_output = self.model.postprocess(self.dataset.adj, outputs)
            acc_val = accuracy(final_output[self.dataset.val_idx], self.labels[self.dataset.val_idx])
            acc_test = accuracy(final_output[self.dataset.test_idx], self.labels[self.dataset.test_idx])
        else:
            if self.mini_batch is False:
                acc_val, acc_test, test_acc_idx = node_cls_evaluate(self.model, self.dataset.val_idx, self.dataset.test_idx,
                                                                    self.labels, self.device, True)
                # map_empirical(self.dataset.adj, self.labels.cpu(), self.dataset.test_idx, test_acc_idx, self.logger, "node")
                # dirw_empirical(self.dataset.adj, self.labels.cpu(), self.dataset.test_idx, test_acc_idx, self.logger)
            else:
                acc_val, acc_test = node_cls_mini_batch_evaluate(self.model, self.dataset.val_idx, self.val_loader,
                                                                 self.dataset.test_idx, self.test_loader, self.labels,
                                                                 self.device)
        return acc_val, acc_test    
