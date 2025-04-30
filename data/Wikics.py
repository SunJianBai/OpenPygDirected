from typing import Optional, Callable
import json
from itertools import chain
import os.path as osp
import torch
from torch_geometric.data import Data, InMemoryDataset, download_url
from torch_sparse import SparseTensor

from data.utils import download_to

class Wikics(InMemoryDataset):
    """
    Args:
        root (string): Root directory where the dataset should be saved.
        transform (callable, optional): A function/transform that takes in an
            :obj:`torch_geometric.data.Data` object and returns a transformed
            version. The data object will be transformed before every access.
            (default: :obj:`None`)
        pre_transform (callable, optional): A function/transform that takes in
            an :obj:`torch_geometric.data.Data` object and returns a
            transformed version. The data object will be transformed before
            being saved to disk. (default: :obj:`None`)
    """

    def __init__(self, root: str, transform: Optional[Callable] = None, pre_transform: Optional[Callable] = None):
        self.url = 'https://github.com/pmernyei/wiki-cs-dataset/raw/master/dataset'
        self.root = osp.join(root, 'wikics')
        super(Wikics, self).__init__(self.root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_file_names(self):
        return ['data.json', 'metadata.json', 'statistics.json']

    @property
    def processed_file_names(self):
        return 'wikics.pt'
    
    @property
    def raw_file_paths(self):
        return [osp.join(self.raw_dir, f) for f in self.raw_file_names]

    def download(self):
        file_path = self.raw_file_paths[0]
        if osp.exists(file_path):
            print(f"File {file_path} already exists. Skipping download.")
            return
        print(f"Downloading roman_empire dataset from {self.url} to {self.raw_dir}")
        download_url(self.url, self.raw_dir) 

    def process(self):
        with open(self.raw_paths[0], 'r') as f:
            loader = json.load(f)

        x = torch.tensor(loader['features'], dtype=torch.float)
        y = torch.tensor(loader['labels'], dtype=torch.long)

        edges = [[(i, j) for j in js] for i, js in enumerate(loader['links'])]
        edges = list(chain(*edges))
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_weight = edge_weight = torch.ones(edge_index.size(1))
        num_nodes = x.shape[0]
        adj = SparseTensor(row=edge_index[0], col=edge_index[1], value=edge_weight, sparse_sizes=(num_nodes, num_nodes))

        train_mask = torch.tensor(loader['train_masks'], dtype=torch.bool).t().contiguous()
        val_mask = torch.tensor(loader['val_masks'], dtype=torch.bool).contiguous()
        test_mask = torch.tensor(loader['test_mask'], dtype=torch.bool)
        stopping_mask = torch.tensor(loader['stopping_masks'], dtype=torch.bool).t().contiguous()
        isSplit = True


        data = Data(x=x, y=y, edge_index=edge_index, edge_weight=edge_weight, adj=adj, num_nodes=num_nodes, isSplit=isSplit, train_mask=train_mask,
                    val_mask=val_mask, test_mask=test_mask,
                    stopping_mask=stopping_mask)

        if self.pre_transform is not None:
            data = self.pre_transform(data)

        torch.save(self.collate([data]), self.processed_paths[0])
        
if __name__ == "__main__":
    dataset_path = osp.join(osp.dirname(osp.realpath(__file__)),'..', 'dataset')
    # dataset = DagDataset(args, 'ogbg_code2', dataset_path)
    data = Wikics(root = dataset_path )
    print(data)
