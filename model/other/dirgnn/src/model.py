import torch
from torch import nn, optim
import pytorch_lightning as pl
from torch_sparse import SparseTensor
import torch.nn.functional as F
from torch.nn import ModuleList, Linear
from torch_geometric.nn import (
    SAGEConv,
    GCNConv,
    GATConv,
    JumpingKnowledge,
)

from  .datasets.data_utils import get_norm_adj


def get_conv(conv_type, input_dim, output_dim, alpha):
    if conv_type == "gcn":
        return GCNConv(input_dim, output_dim, add_self_loops=False)
    elif conv_type == "sage":
        return SAGEConv(input_dim, output_dim)
    elif conv_type == "gat":
        return GATConv(input_dim, output_dim, heads=1)
    elif conv_type == "dir-gcn":
        return DirGCNConv(input_dim, output_dim, alpha)
    elif conv_type == "dir-sage":
        return DirSageConv(input_dim, output_dim, alpha)
    elif conv_type == "dir-gat":
        return DirGATConv(input_dim, output_dim, heads=1, alpha=alpha)
    else:
        raise ValueError(f"Convolution type {conv_type} not supported")


class DirGCNConv(torch.nn.Module):
    def __init__(self, input_dim, output_dim, alpha):
        super(DirGCNConv, self).__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim

        self.lin_src_to_dst = Linear(input_dim, output_dim)
        self.lin_dst_to_src = Linear(input_dim, output_dim)
        self.alpha = alpha
        self.adj_norm, self.adj_t_norm = None, None

    def forward(self, x, edge_index):
        if self.adj_norm is None:
            row, col = edge_index
            num_nodes = x.shape[0]

            adj = SparseTensor(row=row, col=col, sparse_sizes=(num_nodes, num_nodes))
            self.adj_norm = get_norm_adj(adj, norm="dir")

            adj_t = SparseTensor(row=col, col=row, sparse_sizes=(num_nodes, num_nodes))
            self.adj_t_norm = get_norm_adj(adj_t, norm="dir")

        resret = self.alpha * self.lin_src_to_dst(self.adj_norm @ x) + (1 - self.alpha) * self.lin_dst_to_src(
            self.adj_t_norm @ x
        )
        self.adj_norm = None
        self.adj_t_norm = None
        # jzshe debug 算完下一个矩阵时必须清空self.adj_norm，否则又会用上一次的接着算
        return resret


class DirSageConv(torch.nn.Module):
    def __init__(self, input_dim, output_dim, alpha):
        super(DirSageConv, self).__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim

        self.conv_src_to_dst = SAGEConv(input_dim, output_dim, flow="source_to_target", root_weight=False)
        self.conv_dst_to_src = SAGEConv(input_dim, output_dim, flow="target_to_source", root_weight=False)
        self.lin_self = Linear(input_dim, output_dim)
        self.alpha = alpha

    def forward(self, x, edge_index):
        return (
            self.lin_self(x)
            + (1 - self.alpha) * self.conv_src_to_dst(x, edge_index)
            + self.alpha * self.conv_dst_to_src(x, edge_index)
        )


class DirGATConv(torch.nn.Module):
    def __init__(self, input_dim, output_dim, heads, alpha):
        super(DirGATConv, self).__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim

        self.conv_src_to_dst = GATConv(input_dim, output_dim, heads=heads)
        self.conv_dst_to_src = GATConv(input_dim, output_dim, heads=heads)
        self.alpha = alpha

    def forward(self, x, edge_index):
        edge_index_t = torch.stack([edge_index[1], edge_index[0]], dim=0)

        return (1 - self.alpha) * self.conv_src_to_dst(x, edge_index) + self.alpha * self.conv_dst_to_src(
            x, edge_index_t
        )


class DirGNN(torch.nn.Module):
    def __init__(
        self,
        num_features,   # 输入特征维度
        num_classes,    # 输出类别数
        hidden_dim,     # 隐藏层维度
        num_layers=2,   # 网络层数(默认为2)
        dropout=0,      # 将输入中的一些元素随机赋值为0的概率，目的是防止过拟合(默认为0)
        conv_type="dir-gcn",    # 卷积类型(默认为"dir-gcn")
        jumping_knowledge=False,    # 是否使用跳跃连接（支持 "cat" 或 "max" 等模式）(默认为False)
        normalize=False,    # 是否对特征进行归一化(默认为False)
        alpha=1 / 2,    # 图卷积中的参数(默认为1/2)
        learn_alpha=False,  # 是否将alpha设置为可学习参数(默认为False)
    ):
        # tips：关于跳跃连接
        # 跳跃连接（Jumping Knowledge 或 Skip Connection） 是深度学习中一种重要的技术，最初由 ResNet（残差网络）提出并广泛应用于各种神经网络（包括图神经网络 GNN）中。它的核心思想是在网络的深层中引入来自浅层的特征，从而缓解梯度消失、特征丢失等问题。跳跃连接的本质是允许某些层的输出直接跳过中间层，连接到更深层的网络中。这样可以将浅层特征和深层特征进行融合，从而提升模型的表达能力和训练稳定性。在图神经网络中，跳跃连接通常指将不同层的节点嵌入（节点特征）聚合到一起，以便捕获多层次的特征信息。
        super(DirGNN, self).__init__()

        # 这里alpha本来是一个浮点数的变量，乘上torch.ones(1)后被转换成一个张量tensor([alpha])
        self.alpha = nn.Parameter(torch.ones(1) * alpha, requires_grad=learn_alpha) # 使用nn.Parameter()，将alpha注册为模型的一个参数，使得它能够在模型训练的过程中被更新；但同时通过设置requires_grad(是否需要计算梯度)=learn_alpha，可以让我们通过修改learn_alpha自由地控制是否需要让alpha被更新. Parameter()起到的作用是使得alpha有随着训练被更新的权利，而learn_alpha则让我们可以通过修改变量而不该代码来实现对是否更新的控制

        # 初始化该模型的卷积层(self.convs)
        output_dim = hidden_dim if jumping_knowledge else num_classes   # 如果启用了跳跃连接，那么输出维度就定义为隐藏层维度；否则输出维度就定义为类别数（用于分类任务，因为最终输出的矩阵的每一列应当是不同的类别，而每一行表示一个需要识别的对象）
        if num_layers == 1: # 如果卷积层只有1层，则直接跳过hidden_dim，从num_features到output_dim
            self.convs = ModuleList([get_conv(conv_type, num_features, output_dim, self.alpha)])
        else:   # 如果不只有一层，那么就添加多个卷积层，其中第一个卷积层输入维度为num_feature(因为输入的是节点矩阵,其行数表示节点数量,列数表示节点维度)，输出维度为hidden_dim，而中间每个卷积层的输入和输出维度都为hidden_dim，最后一个卷积层的输入维度为hidden_dim，输出维度为output_dim
            self.convs = ModuleList([get_conv(conv_type, num_features, hidden_dim, self.alpha)])
            for _ in range(num_layers - 2):
                self.convs.append(get_conv(conv_type, hidden_dim, hidden_dim, self.alpha))
            self.convs.append(get_conv(conv_type, hidden_dim, output_dim, self.alpha))

        if jumping_knowledge is not None:
            input_dim = hidden_dim * num_layers if jumping_knowledge == "cat" else hidden_dim
            self.lin = Linear(input_dim, num_classes)
            self.jump = JumpingKnowledge(mode=jumping_knowledge, channels=hidden_dim, num_layers=num_layers)

        self.num_layers = num_layers
        self.dropout = dropout
        self.jumping_knowledge = jumping_knowledge
        self.normalize = normalize


    def forward(self, data_in):
        x, edge_index = data_in.x, data_in.edge_index
        xs = [] # 仅用于跳跃连接
        for i, conv in enumerate(self.convs):   # 逐个调用self.convs里面的卷积层，对输入的节点矩阵x(形状为[num_nodes, num_features])进行处理
            x = conv(x, edge_index)
            if i != len(self.convs) - 1 or self.jumping_knowledge:  # 如果不是最后一个卷积层，或者启用了跳跃连接
                x = F.relu(x)   # 先调用激活函数relu()
                x = F.dropout(x, p=self.dropout, training=self.training)    # 对x矩阵进行随机置零，防止过拟合
                if self.normalize:  # 如果启用了归一化
                    x = F.normalize(x, p=2, dim=1)
            xs += [x]   # 将得到的经过处理后的x连接到xs上面去

        if self.jumping_knowledge is not None:  # 如果启用了跳跃连接
            x = self.jump(xs)   # 那么就需要将xs作为x返回，因为跳跃连接需要用到变换过程中所有的x
            x = self.lin(x)     # 而如果没有启用跳跃连接，那么直接返回经过所有卷积层得到的最终结果x(形状为[num_graphs, num_classes])就行了

        # jzshe debug
        return x    # 最终返回的结果是一个[num_nodes, num_classes]的矩阵
                    # 注意，如果在dirgnn的实例化model外面再套了一层GraphClsWrapper的话，那么就会在返回的x基础之上再加上一层求和池化，求和的依据是传入的data的batch(表征每个节点属于哪张图)，得到一个形状为[num_graphs, num_classes]的矩阵，从而由节点的类别分数转换为图的类别分数，第m行n列表示第m张图属于第n类的概率(类别分数)
        # return torch.nn.functional.log_softmax(x, dim=1)


class LightingFullBatchModelWrapper(pl.LightningModule):
    def __init__(self, model, lr, weight_decay, train_mask, val_mask, test_mask, evaluator=None):
        super().__init__()
        self.model = model
        self.lr = lr
        self.weight_decay = weight_decay
        self.evaluator = evaluator
        self.train_mask, self.val_mask, self.test_mask = train_mask, val_mask, test_mask

    def training_step(self, batch, batch_idx):
        x, y, edge_index = batch.x, batch.y.long(), batch.edge_index
        out = self.model(x, edge_index)

        loss = nn.functional.nll_loss(out[self.train_mask], y[self.train_mask].squeeze())
        self.log("train_loss", loss)

        y_pred = out.max(1)[1]
        train_acc = self.evaluate(y_pred=y_pred[self.train_mask], y_true=y[self.train_mask])
        self.log("train_acc", train_acc)
        val_acc = self.evaluate(y_pred=y_pred[self.val_mask], y_true=y[self.val_mask])
        self.log("val_acc", val_acc)

        return loss

    def evaluate(self, y_pred, y_true):
        if self.evaluator:
            acc = self.evaluator.eval({"y_true": y_true, "y_pred": y_pred.unsqueeze(1)})["acc"]
        else:
            acc = y_pred.eq(y_true.squeeze()).sum().item() / y_pred.shape[0]

        return acc

    def test_step(self, batch, batch_idx):
        x, y, edge_index = batch.x, batch.y.long(), batch.edge_index
        out = self.model(x, edge_index)

        y_pred = out.max(1)[1]
        val_acc = self.evaluate(y_pred=y_pred[self.test_mask], y_true=y[self.test_mask])
        self.log("test_acc", val_acc)

    def configure_optimizers(self):
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        return optimizer


def get_model(model_input_dim, hidden_dim, num_layers, model_output_dim, dropout, conv_type, jk, normalize, alpha, learn_alpha):
    return DirGNN(
        num_features=model_input_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_classes=model_output_dim,
        dropout=dropout,
        conv_type=conv_type,
        jumping_knowledge=jk,
        normalize=normalize,
        alpha=alpha,
        learn_alpha=learn_alpha,
    )
