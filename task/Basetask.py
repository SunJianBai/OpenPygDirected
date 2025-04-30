from config.Config import BaseConfig
from typing import List, Union

class BaseTask():
    def __init__(self, logger, dataset, config: Union[BaseConfig,dict]) -> None:
        self.config = config
        self.task_param = self.config["task_param"]
        self.model_param = self.config["model_param"]
        self.data_param = self.config["data_param"]
        self.dataset = dataset
        self.logger = logger
        self.loss_func = None # e.g., nn.CrossEntropyLoss()
        self.eval_metric = None # e.g., accuracy
        # dataset_split作为self.dataset的属性

        return

    
    # 
    def run(self):
        # 从config字典中获得必要参数，为下面的初始化做准备。

        # 初始化dataset

        # 获得dataset split

        # 初始化模型

        # 执行模型preprocess        
        raise NotImplementedError

    def train_epoch(self, train_loader):
        raise NotImplementedError

    def eval_epoch(self, eval_loader):
        raise NotImplementedError

    def runs_norm(self):
        """多次调用run，算运行结果的平均和方差，每次run差别的可能来源：
        1. 随机数种子不同
        2. 使用了不同的数据集划分，例如k折交叉验证的训练范式，此时用固定随机数种子
        来源于PYG-signed-directed中的节点级别和边级别的任务会出现情况2
        其他图级别任务通常只考虑情况1

        求test_metric的平均值
        """ 
        raise NotImplementedError
    def pre_process(self):
        """
        针对特殊任务对数据进行预处理
        
        """
        raise NotImplementedError