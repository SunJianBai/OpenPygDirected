import time

import numpy as np
import torch.nn as nn
from scipy.sparse import csr_matrix
from torch.optim import Adam
from torch.utils.data import DataLoader

from tasks.base_task import BaseTask
from tasks.utils import link_cls_evaluate, link_cls_train, link_cls_mini_batch_train, link_cls_mini_batch_evaluate, map_empirical


class LinkClassification(BaseTask):
    def __init__(self, logger, dataset, model, normalize_times, lr, weight_decay, epochs, early_stop, device,
                 loss_fn=nn.CrossEntropyLoss(), train_batch_size=None, eval_batch_size=None, loss_weight=None):
        super(LinkClassification, self).__init__()
        self.logger = logger
        self.normalize_times = normalize_times
        self.normalize_record = {"val_acc": [], "test_acc": [], "auc_test": [], "f1_test": []}

        dataset.adj = csr_matrix((dataset.observed_edge_weight, (dataset.observed_edge_idx[0], dataset.observed_edge_idx[1])),
                                 shape=(dataset.num_node, dataset.num_node))
        self.dataset = dataset

        self.train_query_edges = self.dataset.train_edge_pairs_idx
        self.train_labels = self.dataset.train_edge_pairs_label
        self.val_query_edges = self.dataset.val_edge_pairs_idx
        self.val_labels = self.dataset.val_edge_pairs_label
        self.test_query_edges = self.dataset.test_edge_pairs_idx
        self.test_labels = self.dataset.test_edge_pairs_label

        self.model_zoo = model
        self.model = model.model_init()
        self.optimizer = Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.epochs = epochs
        self.early_stop = early_stop
        self.loss_fn = loss_fn
        self.device = device
        self.loss_weight = loss_weight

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

        total_epochs_time = []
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
            total_time.append(time.time() - begin_t)
        
        if self.normalize_times > 1:
            logger.info("Optimization Finished!")
            logger.info("Total training time is: {:.4f}s".format(time.time() - normalize_times_st))
            logger.info("Mean Val ± Std Val: {}±{}".format(
                round(np.mean(self.normalize_record["val_acc"]), 2),
                round(np.std(self.normalize_record["val_acc"], ddof=1), 2)))
            logger.info("Mean Test ± Std Test: {}±{}".format(
                round(np.mean(self.normalize_record["test_acc"]), 2),
                round(np.std(self.normalize_record["test_acc"], ddof=1), 2)))
            logger.info("Mean Auc  ± Std Auc:  {}±{}".format(
                round(np.mean(self.normalize_record["auc_test"]), 2),
                round(np.std(self.normalize_record["auc_test"], ddof=1), 2)))
            logger.info("Mean F1   ± Std F1:   {}±{}".format(
                round(np.mean(self.normalize_record["f1_test"]), 2),
                round(np.std(self.normalize_record["f1_test"], ddof=1), 2)))
            logger.info("Mean Epoch ± Std Epoch: {:.4f}s±{:.4f}s, Mean Total ± Std Total: {:.4f}s±{:.4f}s".format(
                np.mean(total_epochs_time), np.std(total_epochs_time),
                np.mean(total_time), np.std(total_time)))

    def execute(self):
        pre_time_st = time.time()
        self.model.preprocess(self.dataset.adj, self.dataset.x)
        pre_time_ed = time.time()

        if self.normalize_times == 1:
            self.logger.info(f"Preprocessing done in {(pre_time_ed - pre_time_st):.4f}s")

        self.model = self.model.to(self.device)
        self.train_labels = self.train_labels.to(self.device)
        self.val_labels = self.val_labels.to(self.device)
        self.test_labels = self.test_labels.to(self.device)

        t_total = time.time()
        best_val = 0.
        best_test = 0.
        best_auc = 0.
        best_f1 = 0.
        stop = 0
        time_list = []
        for epoch in range(self.epochs):
            if stop > self.early_stop:
                self.logger.info("Early stop!")
                break
            t = time.time()
            if self.mini_batch is False:
                loss_train, acc_train = link_cls_train(self.model, self.train_query_edges, self.train_labels,
                                                       self.device, self.optimizer, self.loss_fn, self.loss_weight)
                acc_val, acc_test, auc_test, f1_test = link_cls_evaluate(self.model, self.val_query_edges, self.test_query_edges, 
                                                      self.val_labels, self.test_labels, self.device)
            else:
                loss_train, acc_train = link_cls_mini_batch_train(self.model, self.train_query_edges, self.train_loader,
                                                                  self.train_labels, self.device, self.optimizer,
                                                                  self.loss_fn, self.loss_weight)
                acc_val, acc_test = link_cls_mini_batch_evaluate(self.model, self.val_query_edges, self.val_loader,
                                                                 self.test_query_edges, self.test_loader,
                                                                 self.val_labels, self.test_labels, self.device)
            epoch_time = time.time() - t
            if self.normalize_times == 1:
                self.logger.info("Epoch: {:03d}, loss_train: {:.4f}, acc_train: {:.2f}, acc_val: {:.2f}, "
                                 "acc_test: {:.2f}, auc_test: {:.2f}, macro_f1_test: {:.2f}, time: {:.4f}s".
                                 format(epoch+1, loss_train, acc_train, acc_val, acc_test, auc_test, f1_test, epoch_time))
            time_list.append(epoch_time)
            if acc_val > best_val:
                best_val = acc_val
                best_test = acc_test
                best_auc = auc_test
                best_f1 = f1_test
                stop = 0
            stop += 1

        acc_val, acc_test, auc_test, f1_test, test_acc_idx = link_cls_evaluate(self.model, self.val_query_edges, self.test_query_edges, 
                                                                               self.val_labels, self.test_labels, self.device, True)
        
        # if self.dataset.name not in ["slashdot", "epinions"]:
        #     empirical = map_empirical(self.dataset.adj, self.dataset.y.cpu(), self.test_query_edges, test_acc_idx, self.logger, "edge")
        # else:
        #     empirical = map_empirical(self.dataset.adj, None, self.test_query_edges, test_acc_idx, self.logger, "edge")

        if self.normalize_times == 1:
            self.logger.info("Optimization Finished!")
            self.logger.info("Total training time is: {:.4f}s".format(time.time() - t_total))
            self.logger.info(f'Best val: {best_val:.2f}, best test: {best_test:.2f}, best auc: {best_auc:.2f}, best f1: {best_f1:.2f}')

        self.normalize_record["val_acc"].append(best_val)
        self.normalize_record["test_acc"].append(best_test)
        self.normalize_record["auc_test"].append(best_auc)
        self.normalize_record["f1_test"].append(best_f1)

        return best_test, time_list
