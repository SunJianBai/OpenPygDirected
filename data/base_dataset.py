import os
import os.path as osp

from data.utils import file_exist
from torch.utils.data import Dataset

class NodeDataset(Dataset):
    def __init__(self, root, name, k):
        self.k = k
        self.name = name.lower() if name != "papers100m" else "papers100M"  # 这里的self.name就是配置文件里的dataset_name，也就是你需要处理的数据集
        self.root = osp.join(root, self.name)   # 这里的root就是配置文件里的dataset_path（即/home/ai/jyhan/benchmark/OpenPygDirected/dataset），而修改后的self.root就是配置文件里的dataset_path + dataset_name
        self.raw_dir = osp.join(self.root, "raw")   # 这里的self.processed_dir就是配置文件里的dataset_path + dataset_name/raw，也即/home/ai/jyhan/benchmark/OpenPygDirected/dataset/dataset_name/raw，你需要处理的数据集中存放未处理数据的目录
        self.processed_dir = osp.join(self.root, "processed")   # 这里的self.processed_dir就是配置文件里的dataset_path + dataset_name/processed，也即/home/ai/jyhan/benchmark/OpenPygDirected/dataset/dataset_name/processed，你需要处理的数据集中存放已处理数据的目录
        self.data = None
        self.train_idx, self.val_idx, self.test_idx, self.seed_idx, self.stopping_idx = None, None, None, None, None
        self.preprocess()

    @property
    def raw_file_paths(self):
        raise NotImplementedError

    @property
    def processed_file_paths(self):
        raise NotImplementedError

    def download(self):
        raise NotImplementedError

    def process(self):
        raise NotImplementedError
    

    def preprocess(self):
        if not file_exist(self.raw_file_paths):
            print("Downloading...")
            if not file_exist(self.raw_dir):
                os.makedirs(self.raw_dir)
            self.download()
            print("Downloading done!")

        if not file_exist(self.processed_file_paths):
            print("start Processing...")
            if not file_exist(self.processed_dir):
                os.makedirs(self.processed_dir)
            self.process()
            print("Processing done!")
