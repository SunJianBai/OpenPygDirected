import numpy as np
import random
import torch
import torch.nn.functional as F


class DirectedRandomWalk():
    def __init__(self, n, cof, delta, walk_len, walk_time):
        super(DirectedRandomWalk, self).__init__()
        self.graph = None
        self.feature = None

        self.n = n
        self.delta = delta
        self.cof = cof
        self.walk_len = walk_len
        self.walk_time = walk_time
        
        self.p_feat = {}
        self.p_topo = {}
        self.p_dst = {}
        self.weights = {}

    def walk_one_step(self, walk):
        cur = walk[-1]

        direction = random.randint(0, 1)
        if direction == 0:
            cur_nbrs = list(self.graph.predecessors(cur))
            if len(cur_nbrs) == 0:
                cur_nbrs = list(self.graph.successors(cur))
        else:
            cur_nbrs = list(self.graph.successors(cur))
            if len(cur_nbrs) == 0:
                cur_nbrs = list(self.graph.predecessors(cur))
                
        if len(cur_nbrs) > 0:
            if (cur, direction) in self.p_dst.keys():
                p_dst = self.p_dst[(cur, direction)]
            else:
                p_topo_dst = np.array(torch.tensor([self.p_topo[(cur, cur_nbr)] for cur_nbr in cur_nbrs]))
                p_feat_dst = np.array(torch.tensor([self.p_feat[(cur, cur_nbr)] for cur_nbr in cur_nbrs]))
                p_topo = np.exp(p_topo_dst) / np.sum(np.exp(p_topo_dst))
                p_feat = np.exp(p_feat_dst) / np.sum(np.exp(p_feat_dst))
                p_dst = (p_topo + p_feat) / 2
                self.p_dst[(cur, direction)] = p_dst
            dst = np.random.choice(cur_nbrs, p=p_dst)
        else:
            dst = cur
        
        if len(walk) > self.walk_len:
            if len(walk) < 10:
                if self.feature[walk[0]].equal(self.feature[dst]) or self.feature[walk[0]].equal(self.feature[cur]):
                    walk.append(dst)
                    return walk, True
                else:
                    return walk, False
            else:
                return walk, False
        else:
            walk.append(dst)
            return walk

    def walk(self):
        for u, v in self.graph.edges:
            cosine = torch.cosine_similarity(self.feature[u], self.feature[v], dim=0)
            self.p_feat[(u, v)] = cosine
            self.p_feat[(v, u)] = cosine
            
            if len(list(self.graph.predecessors(u))) == 0:
                self.p_topo[(u, v)] = 1 / len(list(self.graph.successors(u)))
            else:
                if (u, v) in self.p_topo.keys():
                    self.p_topo[(u, v)] += 0.5 / len(list(self.graph.successors(u)))
                else:
                    self.p_topo[(u, v)] = 0.5 / len(list(self.graph.successors(u)))
            
            if len(list(self.graph.successors(v))) == 0:
                self.p_topo[(v, u)] = 1 / len(list(self.graph.predecessors(v)))
            else:
                if (v, u) in self.p_topo.keys():
                    self.p_topo[(v, u)] += 0.5 / len(list(self.graph.predecessors(v)))
                else:
                    self.p_topo[(v, u)] = 0.5 / len(list(self.graph.predecessors(v)))

        max_n = 0
        walks = []
        for node in range(self.n):
            delta = self.delta
            walk_time = 0
            path_feature_list = None
            while delta >= self.delta or walk_time < self.walk_time:
                walk = [node]
                walk_time += 1
                for t in range(self.walk_len):
                    walk = self.walk_one_step(walk)
                walk_flag = True
                while walk_flag:
                    walk, walk_flag = self.walk_one_step(walk)
                path_feat = self._weighted(F.embedding(torch.tensor(walk), self.feature))
                if walk_time == 1:
                    path_feature_list = path_feat
                elif walk_time == 2:
                    path_feature_avg_last = path_feature_list
                    path_feature_list = torch.stack((path_feature_list, path_feat), dim=0)
                    path_feature_avg = path_feature_list.mean(0)
                    delta = torch.norm(path_feature_avg_last - path_feature_avg, 2)
                else:
                    path_feature_avg_last = path_feature_list.mean(0)
                    path_feature_list = torch.cat((path_feature_list, path_feat.unsqueeze(0)), dim=0)
                    path_feature_avg = path_feature_list.mean(0)
                    delta = torch.norm(path_feature_avg_last - path_feature_avg, 2)
            walks.append(path_feature_list)
            max_n = max(len(path_feature_list), max_n)

        padded_data = [torch.zeros(max_n, self.feature.shape[1]) for _ in range(self.n)]
        mask = torch.zeros(self.n, max_n)
        for i, walk in enumerate(walks):
            padded_data[i][:walk.shape[0]] = walk
            mask[i, :walk.shape[0]] = 1
        path_feature = torch.stack(padded_data)

        return path_feature, mask

    def _weighted(self, path):
        if len(path) not in self.weights.keys():
            weights = (self.cof ** torch.arange(len(path), dtype=torch.float32))
            weights /= weights.sum()
            self.weights[len(path)] = weights
            weighted_sum = torch.mv(path.t(), weights)
        else:
            weighted_sum = torch.mv(path.t(), self.weights[len(path)])
            
        return weighted_sum
    