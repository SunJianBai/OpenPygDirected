import numpy as np
import torch

from collections import defaultdict


class map_empirical:
    def __init__(self, adj, labels, test_idx, test_acc_idx, logger, task):
        self.adj = adj
        self.labels = labels
        self.test_idx = test_idx
        self.test_acc_idx = test_acc_idx
        self.logger = logger

        if task == "node":
            self.cal_in_degree()
            self.cal_out_degree()
            self.cal_in_homo()
            self.cal_out_homo()
            self.cal_homo()
        elif task == "edge":
            if labels is not None:
                self.cal_link_homo()
            self.cal_link_motif()

    def cal_in_degree(self):
        self.logger.info("😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲")
        degrees = np.array(self.adj.sum(0))
        dmap = defaultdict(int)
        for i in self.test_idx:
            dmap[degrees[0][i]] += 1
        cmap = defaultdict(int)
        for i in self.test_acc_idx:
            cmap[degrees[0][i]] += 1
        keys = sorted(list(dmap.keys()))
        for key in keys:
            value = dmap[key]
            if key in cmap.keys():
                self.logger.info("in_degree = {:<3d}  amount = {:<4d}  acc = {:.2f}".format(int(key), value, cmap[key]/value*100))
            else:
                self.logger.info("in_degree = {:<3d}  amount = {:<4d}  acc = 0".format(int(key), value))

    def cal_out_degree(self):
        self.logger.info("😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲")
        degrees = np.array(self.adj.sum(1))
        dmap = defaultdict(int)
        for i in self.test_idx:
            dmap[degrees[i][0]] += 1
        cmap = defaultdict(int)
        for i in self.test_acc_idx:
            cmap[degrees[i][0]] += 1
        keys = sorted(list(dmap.keys()))
        for key in keys:
            value = dmap[key]
            if key in cmap.keys():
                self.logger.info("out_degree = {:<3d}  amount = {:<4d}  acc = {:.2f}".format(int(key), value, cmap[key]/value*100))
            else:
                self.logger.info("out_degree = {:<3d}  amount = {:<4d}  acc = 0".format(int(key), value))

    def cal_in_homo(self):
        self.logger.info("😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲")
        src_node, targ_node = self.adj.nonzero()
        edge_idx = torch.tensor(np.vstack((src_node, targ_node)), dtype=torch.long).contiguous()
        num_nodes = self.adj.shape[0]
        hs = torch.zeros(num_nodes)
        degs = torch.bincount(edge_idx[1,:]).float()
        iso_nodes = num_nodes - len(degs)
        for _ in range(iso_nodes):
            tmp = torch.zeros((1))
            degs = torch.hstack((degs, tmp))
        matches = (self.labels[edge_idx[0,:]] == self.labels[edge_idx[1,:]]).float()
        hs = hs.scatter_add(0, edge_idx[1,:], matches) / degs

        homomap = defaultdict(int)
        for i in self.test_idx:
            key = round(hs[i].item(), 2) if not np.isnan(hs[i]) else 1.01
            homomap[key] += 1

        cmap = defaultdict(int)
        for i in self.test_acc_idx:
            key = round(hs[i].item(), 2) if not np.isnan(hs[i]) else 1.01
            cmap[key] += 1

        keys = sorted(list(homomap.keys()))
        for key in keys:
            value = homomap[key]
            if key in cmap.keys():
                self.logger.info("in_homophily = {:.2f}  amount = {:<4d} acc = {:.2f}".format(key, value, cmap[key]/value*100))
            else:
                self.logger.info("in_homophily = {:.2f}  amount = {:<4d} acc = 0".format(key, value))

    def cal_out_homo(self):
        self.logger.info("😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲")
        src_node, targ_node = self.adj.nonzero()
        edge_idx = torch.tensor(np.vstack((src_node, targ_node)), dtype=torch.long).contiguous()
        num_nodes = self.adj.shape[0]
        hs = torch.zeros(num_nodes)
        degs = torch.bincount(edge_idx[0,:]).float()
        iso_nodes = num_nodes - len(degs)
        for _ in range(iso_nodes):
            tmp = torch.zeros((1))
            degs = torch.hstack((degs, tmp))
        matches = (self.labels[edge_idx[0,:]] == self.labels[edge_idx[1,:]]).float()
        hs = hs.scatter_add(0, edge_idx[0,:], matches) / degs

        homomap = defaultdict(int)
        for i in self.test_idx:
            key = round(hs[i].item(), 2) if not np.isnan(hs[i]) else 1.01
            homomap[key] += 1

        cmap = defaultdict(int)
        for i in self.test_acc_idx:
            key = round(hs[i].item(), 2) if not np.isnan(hs[i]) else 1.01
            cmap[key] += 1

        keys = sorted(list(homomap.keys()))
        for key in keys:
            value = homomap[key]
            if key in cmap.keys():
                self.logger.info("out_homophily = {:.2f}  amount = {:<4d} acc = {:.2f}".format(key, value, cmap[key]/value*100))
            else:
                self.logger.info("out_homophily = {:.2f}  amount = {:<4d} acc = 0".format(key, value))

    def cal_homo(self):
        self.logger.info("😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲")
        src_node, targ_node = self.adj.nonzero()
        edge_idx = torch.tensor(np.vstack((src_node, targ_node)), dtype=torch.long).contiguous()
        num_nodes = self.adj.shape[0]
        hs = torch.zeros(num_nodes)

        out_degs = torch.bincount(edge_idx[0,:]).float()
        iso_nodes = num_nodes - len(out_degs)
        for _ in range(iso_nodes):
            tmp = torch.zeros((1))
            out_degs = torch.hstack((out_degs, tmp))

        in_degs = torch.bincount(edge_idx[1,:]).float()
        iso_nodes = num_nodes - len(in_degs)
        for _ in range(iso_nodes):
            tmp = torch.zeros((1))
            in_degs = torch.hstack((in_degs, tmp))

        matches = (self.labels[edge_idx[0,:]] == self.labels[edge_idx[1,:]]).float()
        hs = (hs.scatter_add(0, edge_idx[0,:], matches) + hs.scatter_add(0, edge_idx[1,:], matches)) / (in_degs + out_degs)

        homomap = defaultdict(int)
        for i in self.test_idx:
            key = round(hs[i].item(), 2) if not np.isnan(hs[i]) else 1.01
            homomap[key] += 1

        cmap = defaultdict(int)
        for i in self.test_acc_idx:
            key = round(hs[i].item(), 2) if not np.isnan(hs[i]) else 1.01
            cmap[key] += 1

        keys = sorted(list(homomap.keys()))
        for key in keys:
            value = homomap[key]
            if key in cmap.keys():
                self.logger.info("homophily = {:.2f}  amount = {:<4d} acc = {:.2f}".format(key, value, cmap[key]/value*100))
            else:
                self.logger.info("homophily = {:.2f}  amount = {:<4d} acc = 0".format(key, value))

    def cal_motif(self):
        self.logger.info("😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲")

        test_idx = np.array(self.test_idx)
        test_acc_idx = np.array(self.test_acc_idx)

        adj2 = self.adj.multiply(self.adj.transpose())
        adj3 = self.adj.dot(self.adj).multiply(self.adj.transpose())
        adj4 = self.adj.dot(self.adj).dot(self.adj).multiply(self.adj.transpose())

        src_node2, targ_node2 = adj2.nonzero()
        src_node3, targ_node3 = adj3.nonzero()
        src_node4, targ_node4 = adj4.nonzero()

        motif_map = defaultdict(int)
        for node in test_idx:
            if node in src_node2:
                motif_map[2] += 1
            if node in src_node3:
                motif_map[3] += 1
            if node in src_node4:
                motif_map[4] += 1

        cmap = defaultdict(int)
        for node in test_acc_idx:
            if node in src_node2:
                cmap[2] += 1
            if node in src_node3:
                cmap[3] += 1
            if node in src_node4:
                cmap[4] += 1

        self.logger.info("motif = 2  amount = {:<4d}  acc = {:.2f}".format(motif_map[2], cmap[2]/motif_map[2]*100))
        self.logger.info("motif = 3  amount = {:<4d}  acc = {:.2f}".format(motif_map[3], cmap[3]/motif_map[3]*100))
        self.logger.info("motif = 4  amount = {:<4d}  acc = {:.2f}".format(motif_map[4], cmap[4]/motif_map[4]*100))

    def cal_link_homo(self):
        self.logger.info("😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲")
        total_homo = 0.0
        total_hete = 0.0
        acc_homo = 0.0
        acc_hete = 0.0
        for edge in self.test_idx:
            src_node, target_node = edge[0], edge[1]
            if self.labels[src_node] == self.labels[target_node]:
                total_homo += 1
            else:
                total_hete += 1
        for edge in self.test_acc_idx:
            src_node, target_node = edge[0], edge[1]
            if self.labels[src_node] == self.labels[target_node]:
                acc_homo += 1
            else:
                acc_hete += 1
        self.logger.info("homo amount = {}, hete amount = {}, homo acc = {:.2f}, hete acc = {:.2f}"
                    .format(total_homo, total_hete, 100 * acc_homo / total_homo, 100 * acc_hete / total_hete))

    def cal_link_motif(self):
        self.logger.info("😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲")

        test_idx = np.array(test_idx)
        test_acc_idx = np.array(test_acc_idx)

        adj2 = self.adj.multiply(self.adj.transpose())
        adj3 = self.adj.dot(self.adj).multiply(self.adj.transpose())
        adj4 = self.adj.dot(self.adj).dot(self.adj).multiply(self.adj.transpose())

        edges2 = np.array(list(zip(adj2.nonzero()[0], adj2.nonzero()[1])))
        edges3 = np.array(list(zip(adj3.nonzero()[0], adj3.nonzero()[1])))
        edges4 = np.array(list(zip(adj4.nonzero()[0], adj4.nonzero()[1])))

        motif_map = defaultdict(int)
        for edge in test_idx:
            if edge in edges2:
                motif_map[2] += 1
            if edge in edges3:
                motif_map[3] += 1
            if edge in edges4:
                motif_map[4] += 1

        cmap = defaultdict(int)
        for edge in test_acc_idx:
            if edge in edges2:
                cmap[2] += 1
            if edge in edges3:
                cmap[3] += 1
            if edge in edges4:
                cmap[4] += 1

        if motif_map[2] == 0:
            self.logger.info("motif = 2  amount = 0  acc = 0")
        else:
            self.logger.info("motif = 2  amount = {:<4d}  acc = {:.2f}".format(motif_map[2], cmap[2]/motif_map[2]*100))
        if motif_map[3] == 0:
            self.logger.info("motif = 3  amount = 0  acc = 0")
        else:
            self.logger.info("motif = 3  amount = {:<4d}  acc = {:.2f}".format(motif_map[3], cmap[3]/motif_map[3]*100))
        if motif_map[4] == 0:
            self.logger.info("motif = 4  amount = 0  acc = 0")
        else:
            self.logger.info("motif = 4  amount = {:<4d}  acc = {:.2f}".format(motif_map[4], cmap[4]/motif_map[4]*100))


class dirw_empirical:
    def __init__(self, adj, labels, test_idx, test_acc_idx, logger):
        self.adj = adj
        self.labels = labels
        self.test_idx = test_idx
        self.test_acc_idx = test_acc_idx
        self.logger = logger

        self.cal_homo()
        # self.cal_degree()

    def cal_homo(self):
        self.logger.info("😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲")
        src_node, targ_node = self.adj.nonzero()
        edge_idx = torch.tensor(np.vstack((src_node, targ_node)), dtype=torch.long).contiguous()
        num_nodes = self.adj.shape[0]
        hs = torch.zeros(num_nodes)

        out_degs = torch.bincount(edge_idx[0,:]).float()
        iso_nodes = num_nodes - len(out_degs)
        for _ in range(iso_nodes):
            tmp = torch.zeros((1))
            out_degs = torch.hstack((out_degs, tmp))

        in_degs = torch.bincount(edge_idx[1,:]).float()
        iso_nodes = num_nodes - len(in_degs)
        for _ in range(iso_nodes):
            tmp = torch.zeros((1))
            in_degs = torch.hstack((in_degs, tmp))

        matches = (self.labels[edge_idx[0,:]] == self.labels[edge_idx[1,:]]).float()
        hs = (hs.scatter_add(0, edge_idx[0,:], matches) + hs.scatter_add(0, edge_idx[1,:], matches)) / (in_degs + out_degs)

        homomap = defaultdict(int)
        for i in self.test_idx:
            key = round(hs[i].item(), 1) if not np.isnan(hs[i]) else 1.1
            homomap[key] += 1

        cmap = defaultdict(int)
        for i in self.test_acc_idx:
            key = round(hs[i].item(), 1) if not np.isnan(hs[i]) else 1.1
            cmap[key] += 1

        keys = sorted(list(homomap.keys()))

        mid = len(self.test_idx) // 2
        amount = 0
        square = pow(mid, 2)
        acc_amount = 0
        
        for key in keys:
            value = homomap[key]
            if pow(mid-amount-value, 2) < square:
                amount += value
                acc_amount += cmap[key]
                square = pow(mid-amount, 2)
            else:
                self.logger.info("homophily = low  amount = {:<4d}  acc = {:.2f}".format(amount, acc_amount*100/amount))
                self.logger.info("homophily =high  amount = {:<4d}  acc = {:.2f}".
                                    format(len(self.test_idx)-amount, (len(self.test_acc_idx)-acc_amount)*100/(len(self.test_idx)-amount)))
                break

    def cal_degree(self):
        self.logger.info("😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲😲")
        degrees = np.array(self.adj.sum(1) + self.adj.sum(0))
        dmap = defaultdict(int)
        for i in self.test_idx:
            dmap[degrees[i][0]] += 1
        cmap = defaultdict(int)
        for i in self.test_acc_idx:
            cmap[degrees[i][0]] += 1
        keys = sorted(list(dmap.keys()))

        mid = len(self.test_idx) // 2
        amount = 0
        square = pow(mid, 2)
        acc_amount = 0
        
        for key in keys:
            value = dmap[key]
            if pow(mid-amount-value, 2) < square:
                amount += value
                acc_amount += cmap[key]
                square = pow(mid-amount, 2)
            else:
                self.logger.info("degree = low  amount = {:<4d}  acc = {:.2f}".format(amount, acc_amount*100/amount))
                self.logger.info("degree =high  amount = {:<4d}  acc = {:.2f}".
                                    format(len(self.test_idx)-amount, (len(self.test_acc_idx)-acc_amount)*100/(len(self.test_idx)-amount)))
                break
