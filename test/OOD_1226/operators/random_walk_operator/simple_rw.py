import numpy as np
import random


class SimpleRandomWalk():
    def __init__(self, walk_time, walk_len, n, label):
        super(SimpleRandomWalk, self).__init__()
        self.graph = None

        self.walk_time = walk_time
        self.walk_len = walk_len
        self.n = n
        self.label = label

    def walk(self):
        walks = []
        for node in range(self.n):
            for i in range(self.walk_time):
                walk = [node]
                for j in range(self.walk_len - 1):
                    cur = walk[-1]
                    cur_nbrs = set(self.graph.neighbors(cur))
                    if len(cur_nbrs) > 0:
                        walk.append(random.choice(list(cur_nbrs)))
                    else:
                        walk.append(random.choice(list(self.graph.nodes)))
                walks.append(walk)

        # for i in range(1, self.walk_len+1):
        #     print(sum(len(walk) >= i for walk in walks) / self.n * 100)

        # labels = [self.label[walk] for walk in walks]

        # labels_update = []
        # for label in labels:
        #     ini_label = label[0]
        #     hete = 1
        #     label_update = []
        #     for node_label in label:
        #         if node_label == ini_label:
        #             label_update.append(ini_label)
        #         else:
        #             label_update.append(ini_label + hete)
        #             hete += 1
        #     labels_update.append(label_update)

        # entropys_update = [self.entropy(label_update) for label_update in labels_update]

        # entropy_avg = [0.0] * self.walk_len
        # for entropy in entropys_update:
        #     if len(entropy) == self.walk_len:
        #         entropy_avg = [i + j for i, j in zip(entropy_avg, entropy)]
        # for entropy in entropy_avg:
        #     print(entropy / self.n)
 
        # entropy_up = [0] * self.walk_len
        # entropy_down = [0] * self.walk_len
        # for entropy in entropys_update:
        #     if len(entropy) == self.walk_len:
        #         for i in range(1, self.walk_len):
        #             entropy_up[i] += 1 if entropy[i] > entropy[i-1] else 0
        #             entropy_down[i] += 1 if entropy[i] < entropy[i-1] else 0
        # for i in entropy_up:
        #     print(i * 100 / self.n)
        # print("=======================")
        # for i in entropy_down:
        #     print(i * 100 / self.n)

        return walks

    def entropy(self, labels):
        entropys = []
        obj = {}
        for i in labels:
            if i in obj.keys():
                obj[i] = obj[i] + 1
            else:
                obj[i] = 1
            sum_num = sum(obj.values())
            ent = 0.0
            for word in obj.values():
                p_v = float(int(word)) / sum_num
                ent -= p_v * np.log2(p_v) / np.log2(len(labels))
            entropys.append(ent)

        return entropys
    