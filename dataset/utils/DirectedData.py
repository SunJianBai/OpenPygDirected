import torch
from torch_geometric.data import Data
from torch_geometric.data import DataLoader


# 针对每个图有一个唯一的伴随视图重写的Data类，能在Dataloader合成图批量时自动合并视图的边索引和原图到视图的点映射
# 原图中的每个点对应视图中的1个点，视图中1个点可能对应原图中的1个或者多个点
# 视图的应用在于将有环有向图缩点产生有向无环图 condensation
class AcycViewData(Data):
    def __init__(self, src_data: Data = None, **kwargs):
        super().__init__(**kwargs)
        """
        如果传入 src_data,则将其所有非私有属性拷贝到 MyData;
        然后你可以在这里做其他初始化，如对 subgraph_edge_index 做预处理等。
        """
        super().__init__(**kwargs)

        if src_data is not None:
            # 将 src_data 的属性拷贝到当前对象
            # 注意：__dict__ 中以 "_" 开头的通常是私有或内部属性（如 _store, _num_nodes 等）
            #       这里一般不会去自动复制，可以视情况保留或过滤。
            for key, value in src_data.__dict__.items():
                # 过滤掉 Python 内部属性或以"_"开头的 PyG 私有属性
                if not key.startswith('_'):
                    setattr(self, key, value)

        # 这里可以根据需要，额外添加你自己的逻辑或属性
        # 例如：
        # if not hasattr(self, 'subgraph_edge_index'):
        #     self.subgraph_edge_index = None
        # if not hasattr(self, 'Raw2SubMap'):
        #     self.Raw2SubMap = None
        # if not hasattr(self, 'num_subgraph_nodes'):
        #     self.num_subgraph_nodes = 0
        # if not hasattr(self, 'subgraph_batch'):
        #     self.subgraph_batch = None

    def __cat_dim__(self, key, value, *args, **kwargs):
        # 用于指定合并时在第几维进行拼接
        if key == "subgraph_edge_index":
            # [2, M] 形状，在维度=1上拼接
            return 1
        elif key == "Raw2SubMap":
            # [N] 形状，在维度=0上拼接
            return 0
        elif key == "subgraph_batch":
            # [num_subgraph_nodes] 形状，也是一维
            return 0
        else:
            return super().__cat_dim__(key, value, *args, **kwargs)

    def __inc__(self, key, value, *args, **kwargs):
        # 用于指定合并后给索引/编号加多少偏移量
        if key == "subgraph_edge_index":
            # subgraph_edge_index 里存的是“子图节点索引”
            # 因此要加前面图累计的 num_subgraph_nodes
            return self.num_subgraph_nodes
        elif key == "Raw2SubMap":
            # 同理，Raw2SubMap 里的值也表示子图节点索引，需要偏移
            return self.num_subgraph_nodes
        elif key == "subgraph_batch":
            # subgraph_batch 里每个元素表示“子图编号”
            # 如果单个 Data 中只有一个子图，其实都是 0；
            # 多个子图时可以是 [0,0,0,1,1,1,2,2,...] 这样的编号
            # 合并后需加“本 Data 中子图编号的最大值 + 1”做区分
            return int(value.max()) + 1 if value.numel() > 0 else 0
        else:
            return super().__inc__(key, value, *args, **kwargs)


# from torch_geometric.utils import from_smiles
import random

def convert2mydata(initData):
    # 1. 基于 SMILES 转成 PyG Data
    base_data = initData

    # 2. 假设只生成一个子图(演示)，并假设有 num_subgraph_nodes
    #    以及 subgraph_edge_index / Raw2SubMap 等
    # （此处只是演示随便写一些值，你应在自己真实逻辑里赋值）
    num_subgraph_nodes = 5
    subgraph_edge_index = torch.tensor([[0,1,1,2,2,3],
                                        [1,0,2,1,3,2]], dtype=torch.long)
    Raw2SubMap = torch.randint(0, num_subgraph_nodes, size=(base_data.num_nodes,))

    # 3. 初始化自定义 MyData
    data = AcycViewData() # 最好改成用Data初始化，然后再手动加上子图信息
    data.x = base_data.x
    data.edge_index = base_data.edge_index
    data.num_nodes = base_data.num_nodes

    # 4. 设置子图信息
    data.subgraph_edge_index = subgraph_edge_index
    data.Raw2SubMap = Raw2SubMap
    data.num_subgraph_nodes = num_subgraph_nodes

    # 因为是单子图，这里 subgraph_batch 全部填 0
    data.subgraph_batch = torch.zeros(num_subgraph_nodes, dtype=torch.long)

    # 其他可选属性
    data.mol_features = [1] * random.randint(2, 15)

    return data


if __name__ == '__main__':
    # 随机生成4个节点数为5的图，转成 PyG Data
    data_list = []
    for i in range(4):
        edge_index = torch.randint(0, 5, size=(2, 5))
        vdata = Data(edge_index=edge_index)
        vdata.num_nodes = 5
        tdata = convert2mydata(vdata)
        data_list.append(tdata)


    # 构建自定义 DataLoader，排除 mol_features 做演示
    dl = DataLoader(dataset=data_list, batch_size=2, exclude_keys=['mol_features'])
    for batch in dl:
        print("=== BATCH ===")
        print("batch:", batch)
        print("subgraph_edge_index =>", batch.subgraph_edge_index)
        print("Raw2SubMap =>", batch.Raw2SubMap)
        print("subgraph_batch =>", batch.subgraph_batch)
        print()
