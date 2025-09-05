import torch
# from torch_geometric.data import DataLoader
import torch.optim as optim
import torch.nn.functional as F
from torchvision import transforms
from tqdm import tqdm
import argparse
import time
import numpy as np
import pandas as pd
import os
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')
### importing OGB
from ogb.graphproppred import Evaluator, PygGraphPropPredDataset

### importing utils
from ..utils.dag_LinkPredict.utils1 import ASTNodeEncoder, get_vocab_mapping
### for data transform
from ..utils.dag_LinkPredict.utils1 import augment_edge, encode_y_to_arr, decode_arr_to_seq
from ..utils.dag_LinkPredict.utils2 import ASTNodeEncoder2
### DAGNN
import random
from model.dagnn import DAGNN
from ..utils.dag_LinkPredict.utils2 import augment_edge2
from ..utils.dag_LinkPredict.constants import *
from torch_geometric.data import DataLoader, DataListLoader
# from torch_geometric.nn import DataParallel
from ..utils.dag_LinkPredict.dataloader import DataLoader
from ..utils.dag_LinkPredict.data_parallel import DataParallel
###
import pandas as pd
# make sure summary_report is imported after src.utils (also from dependencies)
from ..utils.dag_LinkPredict.utils2 import *

multicls_criterion = torch.nn.CrossEntropyLoss()

from ..Basetask import BaseTask  # 注意：你给出的BaseTask可能在 .../task/BaseTask.py 文件中
from utils.deterministic import seed_everything
from typing import List, Union
from config.Config import BaseConfig
from model import get_model 
import glob



class LinkPredict(BaseTask):

    def __init__(self, logger, dataset, config_parameter: Union[BaseConfig,dict]) -> None:
        super().__init__(logger, dataset, config_parameter)
        self.loss_func = torch.nn.MSELoss(reduction='sum')
        seed_everything(self.task_param["seed"]) if "seed" in self.task_param else None # task_param、model_param、data_param均自父类BaseTask继承而来
        self.dataset = dataset
        
        # self.model = get_model(self.model_param["model"], self.model_param)
        # self.model = self.model.to( self.task_param['device'])
        
        # 4. 训练逻辑
        # self.optimizer = torch.optim.Adam(
        #     self.model.parameters(),
        #     lr=self.task_param["lr"],
        #     weight_decay=self.task_param["weight_decay"]
        # )
    def train(self, model, device, loader, optimizer, args, evaluator):
        model.train()

        y_true = []
        y_pred = []
        loss_accum = 0
        for step, batch in enumerate(tqdm(loader, desc="Iteration")):
            # one b(atch) per device
            batch = [b for b in batch if not b.x.shape[0] == 1 and not b.batch[-1] == 0 ]
            if batch:
                pred = model(batch)
                optimizer.zero_grad()

                targ = torch.cat([b.len_longest_path.to(device) for b in batch], dim=0)

                loss = multicls_criterion(pred, targ.to(torch.long))  #batch.y.view(-1, ))
                loss.backward()
                if args.clip > 0:
                    torch.nn.utils.clip_grad_norm(model.parameters(), args.clip)
                optimizer.step()

                loss_accum += loss.item()

                y_true.append(targ.view(-1,1).detach().cpu())
                y_pred.append(torch.argmax(pred.detach(), dim=1).view(-1, 1).cpu())

        y_true = torch.cat(y_true, dim=0).numpy()
        y_pred = torch.cat(y_pred, dim=0).numpy()
        # print(y_true)
        # print(y_pred)
        input_dict = {"y_true": y_true, "y_pred": y_pred}
        return loss_accum / (step + 1), evaluator.eval(input_dict)


    def eval(self, model, device, loader, evaluator):
        model.eval()

        y_true = []
        y_pred = []
        for step, batch in enumerate(tqdm(loader, desc="Iteration")):
            # one b(atch) per device
            batch = [b for b in batch if not b.x.shape[0] == 1]
            if batch:
                with torch.no_grad():
                    pred = model(batch)
                # m = [b.len_longest_path.detach().cpu() for b in batch]
                # d = []
                # for b in batch:
                #     d += b.to_data_list()
                # d = [dd.node_depth.max().item() for dd in d]
                y_true1 = [b.len_longest_path.view(-1,1).detach().cpu() for b in batch]
                y_true += y_true1

                y_pred.append(torch.argmax(pred.detach(), dim = 1).view(-1,1).cpu())


        y_pred = torch.cat(y_pred, dim=0)
        y_true = torch.cat(y_true, dim=0).view(y_pred.shape)
        y_true = y_true.numpy()
        y_pred = y_pred.numpy()
        # print(y_true)
        # print(y_pred)
        input_dict = {"y_true": y_true, "y_pred": y_pred}

        return evaluator.eval(input_dict)

    def init_model(args, node_encoder, numclass=275):
        # this was only relevant for regression version
        n = 1
        m = 1
        model = DAGNN(num_vocab=n, max_seq_len=m, emb_dim=args.emb_dim,
                    hidden_dim=args.emb_dim, out_dim=None, encoder=node_encoder,
                    w_edge_attr=args.dagnn_wea, num_layers=args.dagnn_layers, bidirectional=args.dagnn_bidir,
                    agg=args.dagnn_agg, mapper_bias=args.dagnn_mapper_bias > 0,
                    out_wx=args.dagnn_out_wx > 0, out_pool_all=args.dagnn_out_pool_all, out_pool=args.dagnn_out_pool,
                    dropout=args.dagnn_dropout, num_class=numclass)
        return model
    def run(self):
        config = self.config

        # Training settings
        parser = argparse.ArgumentParser(description='GNN baselines on ogbg-code data with Pytorch Geometrics')
        parser.add_argument('--device', type=int, default=0,
                            help='which gpu to use if any (default: 0)')
        parser.add_argument('--gnn', type=str, default=config["task_param"]["gnn"],  #M_DAGNN_GRU,
                            help='GNN gin, gin-virtual, or gcn, or gcn-virtual (default: gcn-virtual)')
        parser.add_argument('--drop_ratio', type=float, default=0,
                            help='dropout ratio (default: 0)')
        parser.add_argument('--max_seq_len', type=int, default=5,
                            help='maximum sequence length to predict (default: 5)')
        parser.add_argument('--num_vocab', type=int, default=5000,
                            help='the number of vocabulary used for sequence prediction (default: 5000)')
        parser.add_argument('--num_layer', type=int, default=5,
                            help='number of GNN message passing layers (default: 5)')
        parser.add_argument('--emb_dim', type=int, default=300,
                            help='dimensionality of hidden units in GNNs (default: 300)')
        parser.add_argument('--batch_size', type=int, default=20,
                            help='input batch size for training (default: 128)')
        parser.add_argument('--epochs', type=int, default=30,
                            help='number of epochs to train (default: 30)')
        parser.add_argument('--num_workers', type=int, default=0,
                            help='number of workers (default: 0)')
        parser.add_argument('--dataset', type=str, default=config["data_param"]["dataset"],
                            help='dataset name (default: ogbg-code2)')

        parser.add_argument('--filename', type=str, default=config["task_param"]["filename"],
                            help='filename to output result (default: )')

        ### DAGNN
        parser.add_argument('--dagnn_wea', type=int, default=config["model_param"]["dagnn_wea"], choices=[0, 1])
        parser.add_argument('--dagnn_layers', type=int, default=config["model_param"]["dagnn_layers"])
        parser.add_argument('--dagnn_bidir', type=int, default=config["model_param"]["dagnn_bidir"], choices=[0, 1])
        parser.add_argument('--dagnn_agg', type=str, default=config["model_param"]["dagnn_agg"])
        parser.add_argument('--dagnn_out_wx', type=int, default=0, choices=[0, 1])
        parser.add_argument('--dagnn_out_pool_all', type=int, default=config["model_param"]["dagnn_out_pool_all"], choices=[0, 1])
        parser.add_argument('--dagnn_out_pool', type=str, default=config["model_param"]["dagnn_out_pool"], choices=[P_ATTN, P_MAX, P_MEAN, P_ADD])
        parser.add_argument('--dagnn_dropout', type=float, default=config["model_param"]["dagnn_dropout"])
        parser.add_argument('--dagnn_mapper_bias', type=int, default=config["model_param"]["dagnn_mapper_bias"], choices=[0, 1])

        parser.add_argument('--dir_data', type=str, default=config["task_param"]["dir_data"],
                            help='... dir')
        parser.add_argument('--dir_results', type=str, default=DIR_RESULTS,
                            help='results dir')
        parser.add_argument('--dir_save', default=config["task_param"]["dir_save"],
                            help='directory to save checkpoints in')
        parser.add_argument('--train_idx', default=config["task_param"]["train_idx"],
                            help='...')
        
        parser.add_argument('--folds', default=config["task_param"]["folds"], type=int,
                            help='...')
        parser.add_argument('--clip', default=config["task_param"]["clip"], type=float,
                            help='...')
        parser.add_argument('--lr', default=config["task_param"]["lr"], type=float,
                            help='learning rate (default: 1e-3)')
        parser.add_argument('--patience', default=config["task_param"]["patience"], type=float,
                            help='learning rate (default: 1e-3)')
        

        SAVE = config["task_param"]["dir_save"]
        NAME = config["task_param"]["filename"]
        CHECKPOINT = ""
        # 查找所有以 NAME 开头的文件
        pattern = os.path.join(SAVE, NAME + '*')
        files = glob.glob(pattern)
        if files:
            # 取第一个找到的文件
            CHECKPOINT = os.path.basename(files[0])
            print(f"checkpoint exists! {files[0]}")
            print(f"using: {CHECKPOINT}")
        else:
            print("No checkpoint found.")

        parser.add_argument('--checkpointing', default=config["task_param"]["checkpointing"], type=int, choices=[0, 1],
                            help='...')
        parser.add_argument('--checkpoint', default=CHECKPOINT,
                            help='...')

        args = parser.parse_args() 

        device = torch.device("cuda:" + str(args.device)) if torch.cuda.is_available() else torch.device("cpu")

        os.makedirs(args.dir_results, exist_ok=True)
        os.makedirs(args.dir_save, exist_ok=True)

        train_file = os.path.join(args.dir_results, args.filename + '_train.csv')
        if not os.path.exists(train_file):
            with open(train_file, 'w') as f:
                f.write("fold,epoch,loss,train,valid,test\n")
        res_file = os.path.join(args.dir_results, args.filename + '.csv')
        if not os.path.exists(res_file):
            with open(res_file, 'w') as f:
                f.write("fold,epoch,bestv_train,bestv_valid,bestv_test\n")

        ### automatic dataloading and splitting
        # dataset = PygGraphPropPredDataset(name=args.dataset, root="dataset" if args.dir_data is None else args.dir_data)
        # dataset.eval_metric = "acc"
        # dataset.task_type = "classification"
        dataset = self.dataset
        split_idx = dataset.get_idx_split()

        if args.train_idx:
            train_idx = pd.read_csv(os.path.join("dataset", "ogbg_code", args.train_idx + ".csv.gz"), compression="gzip", header=None).values.T[0]
            train_idx = torch.tensor(train_idx, dtype = torch.long)
            split_idx['train'] = train_idx

        if not torch.cuda.is_available():
            # args.num_vocab = 69
            split_idx['train'] = list(range(50))
            split_idx['valid'] = list(range(50, 60))
            split_idx['test'] = list(range(60, 70))

        ### set the transform function
        # augment_edge: add next-token edge as well as inverse edges. add edge attributes.
        # encode_y_to_arr: add y_arr to PyG data object, indicating the array representation of a sequence.
        # DAGNN
        augment = augment_edge2 if "dagnn" in args.gnn else augment_edge
        dataset.transform = transforms.Compose([augment])  #, lambda data: encode_y_to_arr(data)])

        ### automatic acc evaluator. takes dataset name as input
        evaluator = Evaluator("ogbg-ppa")

        # dataset.root为数据集的根目录，即/home/ai/jyhan/benchmark/OpenPygDirected/dataset/ogbg_code/data
        nodetypes_mapping = pd.read_csv(os.path.join(dataset.root, 'mapping', 'typeidx2type.csv.gz'))
        # 即/home/ai/jyhan/benchmark/OpenPygDirected/dataset/ogbg_code/data/mapping/typeidx2type.csv.gz
        nodeattributes_mapping = pd.read_csv(os.path.join(dataset.root, 'mapping', 'attridx2attr.csv.gz'))
        # 即/home/ai/jyhan/benchmark/OpenPygDirected/dataset/ogbg_code/data/mapping/attridx2attr.csv.gz
        ### Encoding node features into emb_dim vectors.
        ### The following three node features are used.
        # 1. node type
        # 2. node attribute
        # 3. node depth
        node_encoder = ASTNodeEncoder2(args.emb_dim, num_nodetypes = len(nodetypes_mapping['type']), num_nodeattributes = len(nodeattributes_mapping['attr']), max_depth = 20)

        start_fold = 1
        checkpoint_fn = ""
        train_results, valid_results, test_results = [], [], []     # on fold level

        if args.checkpointing and args.checkpoint:
            s = args.checkpoint[:-3].split("_")
            start_fold = int(s[-2])
            start_epoch = int(s[-1]) + 1

            checkpoint_fn = os.path.join(args.dir_save, args.checkpoint)  # need to remove it in any case

            if start_epoch > args.epochs:  # DISCARD checkpoint's model (ie not results), need a new model!
                args.checkpoint = ""
                start_fold += 1

                results = load_checkpoint_results(checkpoint_fn)
                train_results, valid_results, test_results, train_curve, valid_curve, test_curve = results

        # start
        for fold in range(start_fold, args.folds + 1):
            # fold-specific settings & data splits
            torch.manual_seed(fold)
            random.seed(fold)
            np.random.seed(fold)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(fold)
                torch.backends.cudnn.benchmark = True
                # torch.backends.cudnn.deterministic = True
                # torch.backends.cudnn.benchmark = False

            n_devices = torch.cuda.device_count() if torch.cuda.device_count() > 0 else 1
            train_loader = DataLoader(dataset[split_idx["train"]], batch_size=args.batch_size, shuffle=True,
                                    num_workers = args.num_workers, n_devices=n_devices)
            valid_loader = DataLoader(dataset[split_idx["valid"]], batch_size=args.batch_size, shuffle=False,
                                    num_workers=args.num_workers, n_devices=n_devices)
            test_loader = DataLoader(dataset[split_idx["test"]], batch_size=args.batch_size, shuffle=False,
                                    num_workers=args.num_workers, n_devices=n_devices)

            start_epoch = 1

            # model etc.
            self.model = get_model(self.task_param["gnn"], self.model_param, args, node_encoder)
            self.model = self.model.to(self.task_param['device'])
            model = self.model

            self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.task_param["lr"],
            weight_decay=self.task_param["weight_decay"]
            )

            print("Let's use", torch.cuda.device_count(), "GPUs! -- DataParallel running also on CPU only")
            device_ids = list(range(torch.cuda.device_count())) if torch.cuda.device_count() > 0 else None
            model = DataParallel(model, device_ids)
            model.to(device)

            optimizer = optim.Adam(model.parameters(), lr=args.lr)

            # overwrite some settings
            if args.checkpointing and args.checkpoint:
                # signal that it has been used
                args.checkpoint = ""

                results, start_epoch, model, optimizer = load_checkpoint(checkpoint_fn, model, optimizer)
                train_results, valid_results, test_results, train_curve, valid_curve, test_curve = results
                start_epoch += 1
            else:
                valid_curve, test_curve, train_curve = [], [], []

            # start new epoch
            for epoch in range(start_epoch, args.epochs + 1):
                old_checkpoint_fn = checkpoint_fn
                checkpoint_fn = '%s.pt' % os.path.join(args.dir_save, args.filename + "_" + str(fold) + "_" + str(epoch))

                print("=====Fold {}, Epoch {}".format(fold, epoch))
                loss, train_perf = self.train(model, device, train_loader, optimizer, args, evaluator)
                valid_perf = eval(model, device, valid_loader, evaluator)
                test_perf = eval(model, device, test_loader, evaluator)

                print({'Train': train_perf, 'Validation': valid_perf, 'Test': test_perf})
                with open(train_file, 'a') as f:
                    f.write("{},{},{:.4f},{:.4f},{:.4f},{:.4f}\n".format(fold, epoch, loss, train_perf[dataset.eval_metric], valid_perf[dataset.eval_metric], test_perf[dataset.eval_metric]))

                train_curve.append(train_perf[dataset.eval_metric])
                valid_curve.append(valid_perf[dataset.eval_metric])
                test_curve.append(test_perf[dataset.eval_metric])

                ### DAGNN
                if args.checkpointing:
                    create_checkpoint(checkpoint_fn, epoch, model, optimizer, (train_results, valid_results, test_results, train_curve, valid_curve, test_curve))
                    if fold > 1 or epoch > 1:
                        remove_checkpoint(old_checkpoint_fn)

                best_val_epoch = np.argmax(np.array(valid_curve))
                if args.patience > 0 and best_val_epoch + 1 + args.patience < epoch:
                    print("Early stopping!")
                    break

            print('Finished training for fold {} !'.format(fold)+"*"*20)
            print('Best validation score: {}'.format(valid_curve[best_val_epoch]))
            print('Test score: {}'.format(test_curve[best_val_epoch]))

            with open(res_file, 'a') as f:
                results = [fold, best_val_epoch, train_curve[best_val_epoch], valid_curve[best_val_epoch],test_curve[best_val_epoch]]
                f.writelines(",".join([str(v) for v in results]) + "\n")

            train_results += [train_curve[best_val_epoch]]
            valid_results += [valid_curve[best_val_epoch]]
            test_results += [test_curve[best_val_epoch]]

            results = list(summary_report(train_results)) + list(summary_report(valid_results)) + list(summary_report(test_results))
            # with open(res_file, 'a') as f:
            #     f.writelines(str(fold)+ ",_," + ",".join([str(v) for v in results]) + "\n")
            print(",".join([str(v) for v in results]))

        results = list(summary_report(train_results)) + list(summary_report(valid_results)) + list(summary_report(test_results))
        with open(res_file, 'a') as f:
            f.writelines(str(fold) + ",_," + ",".join([str(v) for v in results]) + "\n")
            # print(",".join([str(v) for v in results]))

        # we might want to add folds later
        # if args.checkpointing:
        #     remove_checkpoint(checkpoint_fn)

    def runs_norm(self):
        """
        多次运行实验，统计 Test 上的平均精度和方差。
        随机数种子列表会在 self.config["task_param"]["seeds"] 中给出。
        """
        import numpy as np

        # 读取在配置文件里定义好的随机种子列表
        seeds = self.config["task_param"].get("seeds", [])
        if not seeds:
            print("[runs_norm] 未在 task_param 中找到 'seeds' 列表，无法执行多次实验。")
            return

        # 用于保存多次运行的测试集精度
        test_acc_list = []

        # 记录原先的 seed（如果有）
        original_seed = self.config["task_param"].get("seed", None)

        # 逐个种子进行实验
        for seed in seeds:
            # print(f"\n[runs_norm] 正在使用随机种子: {seed} 进行训练...")
            self.logger.info("[runs_norm] using random seed: {:02d} training...".format(seed))

            # 设置当前 run 的随机种子
            self.config["task_param"]["seed"] = seed

            # 调用单次训练流程，获取最终 test 精度
            _, _, acc_test_when_best_valid = self.run()

            # 记录本次试验的 test 精度
            test_acc_list.append(acc_test_when_best_valid)

        # 还原之前的 seed（可选）
        if original_seed is not None:
            self.config["task_param"]["seed"] = original_seed

        # 将结果转换为 NumPy，计算平均和标准差
        test_acc_array = np.array(test_acc_list)
        mean_acc = test_acc_array.mean()
        std_acc = test_acc_array.std()
        self.logger.info("==================== Results ====================")
        self.logger.info(f"Seeds: {seeds}")
        self.logger.info(f"Test Acc List: {test_acc_list}")
        self.logger.info(f"Mean Test Acc: {mean_acc:.4f}")
        self.logger.info(f"Std  Test Acc: {std_acc:.4f}")
        self.logger.info("========================================================\n")
    