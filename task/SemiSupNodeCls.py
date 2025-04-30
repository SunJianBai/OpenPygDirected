
# 内部类相互之间都使用相对导入
from .Basetask import BaseTask
from ..config.Config import BaseConfig

import os
import os.path as osp
import torch
import torch.nn as nn
from sklearn import metrics

# 以下导入根据你项目中 PyG 相关的函数和类进行调整
from torch_geometric_signed_directed.data import load_directed_real_data
from torch_geometric_signed_directed.nn.directed import DGCN_node_classification
from torch_geometric_signed_directed.utils import directed_features_in_out

import copy

class SemiSupNodeCls(BaseTask):
    """
    将半监督节点分类的训练流程整合到基于 BaseTask 的 Benchmark 框架中。
    每次在 `run(split_idx)` 中重新构造模型对象，实现参数的『重置』。
    """

    def __init__(self, logger, dataset, config_parameter: BaseConfig) -> None:
        """
        参数说明：
            config_parameter: 基于 BaseConfig 的配置实例，包含 model_param, task_param, data_param 等。
        """
        super().__init__(logger, dataset, config_parameter)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 定义损失函数和评价指标
        self.loss_func = nn.NLLLoss()
        self.eval_metric = metrics.accuracy_score

        # 从 config 中获取必要超参数
        self.epochs = self.config.task_param.get("epochs", 200)               # 例如: 200
        self.lr = self.config.model_param.get("lr", 1e-2)                     # 例如: 1e-2
        self.weight_decay = self.config.model_param.get("weight_decay", 5e-4) # 例如: 0.0005
        self.hidden_dim = self.config.model_param.get("hidden_dim", 16)       # 例如: 16

        # 准备数据，将相关信息（如 n_splits, num_features, label_dim 等）保存在成员变量里
        self._prepare_data()

    def _prepare_data(self):
        """
        仅负责加载数据并保存相关属性，不在此初始化模型。
        """
        dataset_str = self.config.data_param.get("dataset", "webkb/cornell")
        # 当前文件的父目录下的dataset
        default_dataset_root_str = osp.join(osp.dirname(osp.realpath(__file__)), '..', 'dataset')
        dataset_root_str = self.config.data_param.get("dataset_root", default_dataset_root_str)
        dataset_path = osp.join(dataset_root_str,  dataset_str)
        dataset_name = dataset_str.split("/")

        # 加载数据到 self.data
        data = load_directed_real_data(
            dataset=dataset_name[0],
            root=dataset_path,
            name=dataset_name[1]
        ).to(self.device)
        self.data = data

        # 如果你的数据不包含多列mask（train_mask.shape[1]]），请根据实际需求进行更改
        self.n_splits = data.train_mask.shape[1]  

        # 记录特征和类别数，以便每次 run 时构造模型
        self.num_features = data.x.size(1)
        self.label_dim = (data.y.max() - data.y.min() + 1).cpu().item()

    def run(self, split_idx: int = 0):
        """
        针对给定的 split_idx 执行一次独立的训练和测试。
        不再使用 reset_parameters()，而是每次都重新构造一个模型对象。
        
        参数:
            split_idx: 用于选择 train_mask, val_mask, test_mask 的列索引
        返回:
            test_acc: 测试集在该 split 下的准确率
        """
        # 1. 重新构造模型
        self.model = DGCN_node_classification(
            num_features=self.num_features,
            hidden=self.hidden_dim,
            label_dim=self.label_dim
        ).to(self.device)

        # 2. 初始化优化器
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay
        )

        # 3. 训练 + 验证
        for epoch in range(self.epochs):
            train_loss, train_acc = self.train_epoch(split_idx)
            val_acc = self.eval_epoch(split_idx, mode='val')

            # 仅示例打印
            print(
                f"[Split {split_idx:02d}] Epoch: {epoch:03d}, "
                f"Train_Loss: {train_loss:.4f}, Train_Acc: {train_acc:.4f}, "
                f"Val_Acc: {val_acc:.4f}"
            )

        # 4. 测试
        test_acc = self.eval_epoch(split_idx, mode='test')
        print(f"[Split {split_idx:02d}] Test_Acc: {test_acc:.4f}")
        return test_acc

    def train_epoch(self, split_idx):
        """
        执行一次训练，并返回 train_loss 和 train_acc
        参数说明：
            split_idx: 当前使用的训练集 mask 列索引
        """
        self.model.train()
        data = copy.copy(self.data)

        # 生成 DGCN 所需的 in/out 特征
        edge_index, edge_in, in_weight, edge_out, out_weight = directed_features_in_out(
            data.edge_index, data.x.size(0), data.edge_weight
        )

        # 前向传播
        out = self.model(
            data.x, 
            edge_index,
            edge_in=edge_in,
            in_w=in_weight,
            edge_out=edge_out,
            out_w=out_weight
        )

        # 计算 loss
        train_mask = data.train_mask[:, split_idx]
        loss = self.loss_func(out[train_mask], data.y[train_mask])

        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # 计算 train accuracy
        _, pred = out.max(dim=1)
        train_acc = self.eval_metric(
            data.y[train_mask].cpu().numpy(),
            pred[train_mask].cpu().numpy()
        )
        return loss.item(), train_acc

    def eval_epoch(self, split_idx, mode='val'):
        """
        在验证集或测试集上做评估，并返回 accuracy。
        参数说明：
            split_idx: 当前使用的验证/测试集 mask 列索引
            mode: 'val' 或 'test'
        """
        self.model.eval()
        data = copy.copy(self.data)
        with torch.no_grad():
            edge_index, edge_in, in_weight, edge_out, out_weight = directed_features_in_out(
                data.edge_index, data.x.size(0), data.edge_weight
            )
            out = self.model(
                data.x,
                edge_index,
                edge_in=edge_in,
                in_w=in_weight,
                edge_out=edge_out,
                out_w=out_weight
            )

        if mode == 'val':
            mask = data.val_mask[:, split_idx]
        elif mode == 'test':
            mask = data.test_mask[:, split_idx]
        else:
            raise ValueError(f"Unknown eval mode: {mode}")

        _, pred = out.max(dim=1)
        eval_acc = self.eval_metric(
            data.y[mask].cpu().numpy(),
            pred[mask].cpu().numpy()
        )
        return eval_acc

    def runs_norm(self):
        """
        多次调用 run，每次针对一个不同的 split_idx。
        统计每次 run 的测试结果，可计算平均值、方差等信息。
        """
        results = []
        for split_idx in range(self.n_splits):
            print(f"\n===== Run for split {split_idx} =====")
            test_acc = self.run(split_idx)
            results.append(test_acc)

        # 这里简单示例计算平均值，你也可以同时计算方差、置信区间等
        avg_acc = sum(results) / len(results)
        print(f"\nAll splits done. Mean Test Accuracy = {avg_acc:.4f}")
        # 也可以在此返回 results 或进行更多记录和可视化
