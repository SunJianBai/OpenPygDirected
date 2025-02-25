from torch_geometric.datasets import MalNetTiny
from ...data.feature.dirDegree import node_feature_gen
from ...data.BaseDataset import BaseDataset

class MalNetTinyDataset(BaseDataset):
    def __init__(self, dataset_path):
        
        raw_train_dataset = MalNetTiny(root=dataset_path, split='train')
        raw_valid_dataset = MalNetTiny(root=dataset_path, split='val')
        raw_test_dataset = MalNetTiny(root=dataset_path, split='test')
        train_datalist = self.make_splitted_datalist(raw_train_dataset)
        valid_datalist = self.make_splitted_datalist(raw_valid_dataset)
        test_datalist = self.make_splitted_datalist(raw_test_dataset)
        # 产生对应的train, valid, test 的idx，然后合并产生总的datalist
        total_datalist = train_datalist + valid_datalist + test_datalist
        # 分别生成train, valid, test的数据集
        self.train_idx = range(0, len(train_datalist))
        self.valid_idx = range(len(train_datalist), len(train_datalist) + len(valid_datalist))
        self.test_idx = range(len(train_datalist) + len(valid_datalist), len(total_datalist))
        super(MalNetTinyDataset, self).__init__(data_list=total_datalist)
        return

    def make_splitted_datalist(self, dataset):
        data_list = []
        for data in dataset:
            node_feature_gen(data) # 生成后的节点特征存储在data.x中
            data_list.append(data)
        return data_list