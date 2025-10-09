# 核心功能点

- 1兼容PYG框架
- 2补充DAG-GNN和DAG数据集（图级别任务）
- 3结构化的超参数配置：(用py文件进行超参数配置、调参和管理，灵活方便、清晰)
- 4超参数调优框架集成，demo中展示了集成ray_tune框架的方法，让实验的run和tune共用一套训练流程和超参数配置。
- 5模块化预处理：将部分模型需要的特定预处理过程和数据集的统一预处理过程分离。适用于部分DAG-GNN、位置编码、子图级别特征提取的神经网络模块的预处理，让用户在新的数据集上应用这些模型时不需要手动去修改数据集类的preprocess过程，增强框架的可扩展性。

# demo讲解

现有的框架demo已经实现了核心功能点中的1,3,4,5并且可以在MalNetTiny这个有向图图分类任务上进行完整的实验流程。
核心功能点2已经给出了demo接口，但是还没有可以跑的实验流程，具体的实现可以参考jzshe的Rethinking Positional Encodings for Directed Graphs代码仓库。

下面说明已有demo的组织逻辑和用法：

OpenPygDirected/
├── __init__.py
├── 4.26 ~ 5.2.md
├── CurProgress.md
├── demoflow.py
├── example_dag_BN.py
├── example_dag_GraphReg.py
├── example_dag_LinkPredict.py
├── example_dag_NA.py
├── example_dig_Clustering.py
├── example_dig_GraphCl.py
├── example_dig_linkCls.py
├── example_dig_linkPredict.py
├── example_dig_NodeCl.py
├── examplerag.py
├── extractdata.py
├── logger.py
├── main_graph.py
├── main_node.py
├── print.py
├── readme.md
├── test.py
├── processed/
│   └── graphs.pt
├── raw/
│   ├── graphs.pkl
│   └── split.pkl
├── config/
│   ├── Config.py
│   ├── __init__.py
│   ├── __pycache__/
│   ├── dag/
│   └── dig/
├── data/
│   ├── __init__.py
│   ├── Actor.py
│   ├── ... (大量数据集相关py文件)
│   ├── __pycache__/
│   ├── dagdata/
│   ├── data_util/
│   ├── digdata/
│   └── feature/
├── dataset/
│   ├── __pycache__/
│   ├── actor/
│   ├── air/
│   ├── am_computer/
│   ├── ... (大量子文件夹)
│   └── utils/
├── examples/
│   ├── cuda-keyring_1.1-1_all.deb
│   ├── graphCls_main.py
│   └── ...
├── graphClustering/
│   └── ...
├── log/
├── logger/
├── model/
├── results/
├── task/
├── temtest/
├── test/
└── utils/

```
dgbenchmark/OpenPygDirected/examples/confdict/config_MalNetTiny_runs_graphcls.py
其核心点是一个config_dict字典，其中必须包含"task_param"， "model_param"，"data_param"这3个键，对应的值也是字典。
可以使用注释，以及中间变量、条件语句来构造合适的配置文件，所有的配置全部由配置文件给出

## GraphCls实验运行

运行前请指定py配置文件路径
打开dgbenchmark/OpenPygDirected/examples/graphCls_main.py文件
找到下面的位置,将conf_file_name改为你要运行的配置文件名

```

if __name__ == "__main__":

# 假设你已有相应的 DASBMConfig，或直接用 BaseConfig

# 获取当前文件所在的路径

current_dir = os.path.dirname(os.path.abspath(__file__))
config = BaseConfig(root_dir=current_dir)
conf_file_name = "config_MalNetTiny_runs_graphcls.py"

然后执行下列命令运行实验
cd OpenPygDirected/examples
python graphCls_main.py

运行实验时，GraphCls根据传入的配置文件字典config_parameter来执行。
若launch_mode=0则直接执行run，launch_mode=1则执行runs_norm，launch_mode=2则执行tune。

### run

初始化相应的模型，读取相应的数据集，并对数据集执行模型相关的预处理，然后循环执行train和eval的流程epochs次。

### runs_norm

多次调用run，算运行结果的平均和方差，每次run使用的随机数种子seed不同

### tune

通过dgbenchmark/OpenPygDirected/examples/confdict/config_MalNetTiny_tune_graphcls.py中指定的hp.choice("hidden_dim", [8,16])超参数搜索空间自动实例化多个trial，由ray_tune框架根据验证集上评估指标"acc_valid"执行调参中的动态剪枝，即提前终止一些训练时acc_valid很差的trial，其他trial会得到完整的训练，最终通过best_acc_valid来确定最好的trial，并且根据这个trial对象找到acc_test_when_best_valid作为测试集上的汇报结果。

## 模块化预处理

demo中的MalNetTiny数据集来源于PYG，但是它没有节点特征，我们利用BaseDataset进行封装，并且给它加上了出度、入度作为特征，见dgbenchmark/OpenPygDirected/dataset/MalNetTiny/maldataset.py

BaseDataset是对`LIST[PYG.Data]`的包装，它的优势在于允许用户直接修改内部的Data(图对象),便于在加载好数据集以后根据模型的要求执行特定的预处理过程，从而达到模块化预处理的效果。PYG自带的InmemoryDataset不允许用户直接修改其内部的data属性(因为用户只能从中取出Data对象的浅拷贝，所以data.new_attr = new_value是无效的),而BaseDataset是允许用户直接修改data属性的。

继承于BaseModel的dagnn就用了这种机制，为要用的数据集加上MPNN时需要的拓扑排序信息。
见：
dgbenchmark/OpenPygDirected/nn/BaseModel.py
dgbenchmark/OpenPygDirected/nn/dagnn

# 需要修改部分

## 数据集部分

data只用来存放原始数据集，以及将原始数据集加载为统一图对象的函数
dataset用来存放每个原始数据集对应的统一图对象，以及对统一图对象进行处理的函数
添加login功能
task的run函数是否包含太多工作，应当把初始化工作迁到task的init函数中
demoflow展示理想化工作流

## 工作重点

重点区分有向图和有向无环图
有向无环图特殊的下游任务
dsbm




# DIG

## DIG数据集

* [X]  **washington**
* [X]  **telegram**
* [X]  **chameleonfilterdir**
* [X]  **squirrelfilterdir**
* [X]  **actor**
* [X]  **cora_full**
* [X]  **migration**
* [X]  **roman_empire**
* [X]  **genuis**
* [X]  **Toloklers**
* [X]  **wiki**
* [X]  **AM-PHOTO**
* [X]  **AM-COMPUTER**
* [X]  **Cornell**
* [X]  **Texas**
* [X]  **Wisconsin**
* [X]  **cornell**
* [X]  **Arxiv-Year**
* [ ]  ……

## DIG 模型

* [X]  DIGRAC  [https://github.com/sherylhyx/digrac_directed_clustering](https://github.com/sherylhyx/digrac_directed_clustering)
* [X]  gcn
* [ ]  gat
* [X]  dirgcn
* [X]  dirgat
* [X]  dirsage
* [X]  mgc
* [X]  digae
* [ ]  DGCN  [ZhuangCY/DGCN：双图卷积网络](https://github.com/ZhuangCY/DGCN)
* [ ]  DiGCN [ https://github.com/flyingtango/DiGCN](https://github.com/flyingtango/DiGCN)
* [ ]  MagNet [ https://github.com/matthew-hirn/magnet](https://github.com/matthew-hirn/magnet)
* [X]  MGC [ https://github.com/hazdzz/MGC_v2](https://github.com/hazdzz/MGC_v2)
* [X]  FaberNet  [https://github.com/ChristianKoke/Holonets](https://github.com/ChristianKoke/Holonets)
* [ ]  edGNN  [ https://github.com/guillaumejaume/edGNN](https://github.com/guillaumejaume/edGNN)
* [X]  DiGAE  [https://github.com/gidiko/DiGAE](https://github.com/gidiko/DiGAE)
* [ ]  D-HYPR [ https://github.com/hongluzhou/dhypr](https://github.com/hongluzhou/dhypr)
* [X]  A2DUG  [https://github.com/seijimaekawa/a2dug](https://github.com/seijimaekawa/a2dug)
* [X]  Dir-GNN  [https://github.com/emalgorithm/directed-graph-neural-network](https://github.com/emalgorithm/directed-graph-neural-network)
* [X]  ADPA  [https://github.com/Anonymous007008/ADPA](https://github.com/Anonymous007008/ADPA)
* [ ]  LightDiC  [ https://github.com/xkLi-Allen/LightDiC](https://github.com/xkLi-Allen/LightDiC)

## DIG下游任务

* [X]  **semi-supervised nodes classification  (半监督节点分类)**
  * [X]  gcn
  * [ ]  gat
  * [X]  dirgcn
  * [X]  dirgat
  * [X]  dirsage
  * [X]  mgc
  * [X]  digae
  * [X]  DGCN  [ZhuangCY/DGCN：双图卷积网络](https://github.com/ZhuangCY/DGCN)
  * [ ]  DiGCN [ https://github.com/flyingtango/DiGCN](https://github.com/flyingtango/DiGCN)
  * [ ]  MagNet [ https://github.com/matthew-hirn/magnet](https://github.com/matthew-hirn/magnet)
  * [X]  MGC [ https://github.com/hazdzz/MGC_v2](https://github.com/hazdzz/MGC_v2)
  * [X]  FaberNet  [https://github.com/ChristianKoke/Holonets](https://github.com/ChristianKoke/Holonets)
  * [X]  DiGAE  [https://github.com/gidiko/DiGAE](https://github.com/gidiko/DiGAE)
  * [X]  D-HYPR [ https://github.com/hongluzhou/dhypr](https://github.com/hongluzhou/dhypr)
  * [X]  A2DUG  [https://github.com/seijimaekawa/a2dug](https://github.com/seijimaekawa/a2dug)
  * [X]  Dir-GNN  [https://github.com/emalgorithm/directed-graph-neural-network](https://github.com/emalgorithm/directed-graph-neural-network)
  * [X]  ADPA  [https://github.com/Anonymous007008/ADPA](https://github.com/Anonymous007008/ADPA)
  * [X]  LightDiC  [ https://github.com/xkLi-Allen/LightDiC](https://github.com/xkLi-Allen/LightDiC)
* [ ]  **Link prediction  (链路预测)**
  * [ ]  DiGCN [ https://github.com/flyingtango/DiGCN](https://github.com/flyingtango/DiGCN)
  * [ ]  MagNet [ https://github.com/matthew-hirn/magnet](https://github.com/matthew-hirn/magnet)
  * [ ]  D-HYPR [ https://github.com/hongluzhou/dhypr](https://github.com/hongluzhou/dhypr)
* [X]  **Link Classification (链路分类)**
  * [X]  LightDiC  [ https://github.com/xkLi-Allen/LightDiC](https://github.com/xkLi-Allen/LightDiC)
* [ ]  **graph-classification  （图分类）**
  * [ ]  edGNN  [ https://github.com/guillaumejaume/edGNN](https://github.com/guillaumejaume/edGNN)
* [X]  **~~binary edge classification  （二元边分类）~~（未开源）**
* [X]  **~~synthetic subgraph detection  （合成子图检测）~~（未开源）**
* [X]  **directed graph clustering  （图聚类）**
  * [X]  DIGRAC  [https://github.com/sherylhyx/digrac_directed_clustering](https://github.com/sherylhyx/digrac_directed_clustering)
* [X]  **~~graph regression  （图回归）~~ （未开源）**


| **论文**                 | **链接**                                                                                              | **数据集**                                                                                                                                            | **下游任务**                                              | **模型**                  | **代码链接**                                                         | **分类**          |
| ------------------------ | ----------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------- | ------------------------- | -------------------------------------------------------------------- | ----------------- |
| **DGCN**                 | [链接](https://arxiv.org/abs/1907.08990)                                                              | **Blogs, Wikipedia, Email, Cora-cite**                                                                                                                | **semi-supervised nodes classification**                  | **DGCN**                  |                                                                      | **dig(spectral)** |
| **MOTIFNET**             | [链接](https://arxiv.org/abs/1802.01572)                                                              | **Cora**                                                                                                                                              | **semi-supervised nodes classification**                  | **MOTIFNET**              |                                                                      | **dig(spectral)** |
| **FDGCN**                | [链接](https://ieeexplore.ieee.org/document/9106312)                                                  | **Cora, CiteSeer, Pubmed**                                                                                                                            | **semi-supervised nodes classification**                  | **FDGCN and MMSBM-FDGCN** |                                                                      | **dig(spectral)** |
| **DiGCN**                | [链接](https://proceedings.neurips.cc/paper/2020/hash/cffb6e2288a630c2a787a64ccc67097c-Abstract.html) | **CORA-ML, CITESEER, AM-PHOTO, AM-COMPUTER**                                                                                                          | **semi-supervised nodes classification, Link prediction** | **DiGCN**                 | [链接](https://github.com/flyingtango/DiGCN)                         | **dig(spectral)** |
| **MagNet**               | [链接](https://arxiv.org/abs/2102.11391)                                                              | **Cornell, Texas, Wisconsin, Cora-ML, CiteSeer, Telegram, Score**                                                                                     | **link prediction, node classification**                  | **MagNet**                | [链接](https://github.com/matthew-hirn/magnet)                       | **dig(spectral)** |
| **MGC**                  | [链接](https://arxiv.org/abs/2110.07570)                                                              | **Cora, CiteSeer, PubMed, Cornell, Texas, Washington, Wisconsin**                                                                                     | **node classification**                                   | **MGC**                   | [链接](https://github.com/hazdzz/MGC_v2)                             | **dig(spectral)** |
| **FaberNet**             | [链接](https://arxiv.org/abs/2310.02232)                                                              | **Chameleon, Squirrel, Arxiv-Year, Snap-Patents, Roman-Empire**                                                                                       | **node classification, graph regression**                 | **FaberNet**              | [链接](https://github.com/ChristianKoke/Holonets)                    | **dig(spectral)** |
| **EDGNN**                | [链接](https://arxiv.org/abs/1904.08745)                                                              | **MUTAG, PTC FM, PTC FR, PTC MM, PTC MR, AIFB, MUTAG**                                                                                                | **graph classification, Node classification**             | **edGNN**                 | [链接](https://github.com/guillaumejaume/edGNN)                      | **dig(spatial)**  |
| **DGCN**                 | [链接](https://arxiv.org/abs/2004.13970)                                                              | **Cora-Full, Cora-ML, CiteSeer, DBLP, PubMed, Amazon-Photo, Amazon-Compute**                                                                          | **Semi-Supervised Node Classification**                   | **DGCN**                  |                                                                      | **dig(spatial)**  |
| **DiGAE**                | [链接](https://arxiv.org/abs/2202.12449)                                                              | **CoraML, CiteSeer**                                                                                                                                  | **link prediction**                                       | **DiGAE**                 | [链接](https://github.com/gidiko/DiGAE)                              | **dig(spatial)**  |
| **D-HYPR**               | [链接](https://arxiv.org/abs/2112.11734)                                                              | **Air, Cora, Blog, Survey, DBLP, CiteSeer, Wiki**                                                                                                     | **Semi-supervised Node Classification, Link Prediction**  | **D-HYPR**                | [链接](https://github.com/hongluzhou/dhypr)                          | **dig(spatial)**  |
| **GRANDE**               | [链接](https://arxiv.org/abs/2302.02101)                                                              | **Bitcoin-OTC, Bitcoin-Apha, AML**                                                                                                                    | **binary edge classification**                            | **GRANDE**                |                                                                      | **dig(spatial)**  |
| **DIGRAC**               | [链接](https://arxiv.org/abs/2106.05194)                                                              | **Telegram, Blog, Migration, WikiTalk, Lead-Lag**                                                                                                     | **clustering task**                                       | **DIGRAC**                | [链接](https://github.com/sherylhyx/digrac_directed_clustering)      | **dig(spatial)**  |
| **A2DUG**                | [链接](https://arxiv.org/abs/2306.08274v1)                                                            | **chameleon, squirrel, genius, arxiv-year, ogbn-arxiv, pokec, snap-patents, wiki**                                                                    | **node classification**                                   | **A2DUG**                 | [链接](https://github.com/seijimaekawa/a2dug)                        | **dig(spatial)**  |
| **Dir-GNN**              | [链接](https://arxiv.org/abs/2305.10498)                                                              | **Citesee-Full, Cora-ML, OGBN-Arxiv, Chameleon, Squirrel, Arxiv-Year, Snap-Patents, Roman-Empire**                                                    | **node classification**                                   | **Dir-GNN**               | [链接](https://github.com/emalgorithm/directed-graph-neural-network) | **dig(spatial)**  |
| **Directed Multigraphs** | [链接](https://arxiv.org/pdf/2306.11586)                                                              | **Arxiv-Year, Chameleon, Squirrel, AML, ETH**                                                                                                         | **synthetic subgraph detection**                          | **Multi-**                |                                                                      | **dig(spatial)**  |
| **ADPA**                 | [链接](https://arxiv.org/abs/2312.04111)                                                              | **CoraML, CiteSeer, PubMed, Toloklers, WikiCS, Amazon-computers, Texas, Cornell, Wisconsin, Chameleon, Squirrel, Actor, Roman-empire, Amazon-rating** | **node classification**                                   | **ADPA**                  | [链接](https://github.com/Anonymous007008/ADPA)                      | **dig(spatial)**  |
| **LightDiC**             | [链接](https://arxiv.org/pdf/2401.11772)                                                              | **CoraML, Citeseer, papers100M, Slashdot, Epinions, WikiCS, WikiTalk**                                                                                | **node classification, link prediction**                  | **LightDiC**              | [链接](https://github.com/xkLi-Allen/LightDiC)                       | **dig(spatial)**  |

# DAG

## DAG 数据集

* [X]  **NA**
* [X]  **BN**
* [X]  **OGBG-CODE2**
* [ ]  **Self-citation**
* [ ]  DASBM(DAG SBM)


| **数据集名称**     | **来源**                          | **节点类型**             | **特征说明**                     | **标签说明**          | **用途**           |
| ------------------ | --------------------------------- | ------------------------ | -------------------------------- | --------------------- | ------------------ |
| **NA**             | **ENAS 神经网络结构图**           | **操作类型 one-hot**     | **结构图为 DAG，图中层次已给出** | **CIFAR-10 上准确率** | **架构性能预测**   |
| **BN**             | `bnlearn`R包                      | **节点索引 one-hot**     | **拓扑排序后的节点索引**         | **BIC Score**         | **贝叶斯网络评估** |
| **OGBG-CODE2**     | **GitHub Python 方法的 AST**      | **NodeType, Depth**      | **较复杂的结构、属性、索引等**   | **函数名的token预测** | **序列建模**       |
| **Self-citation**  | **学者的自引网络**                | **Year, Citation Count** | **表示发表时间与影响力**         | **是否为高被引论文**  | **节点分类**       |
| **DASBM(DAG SBM)** | **修改自 stochastic_block_model** | **指定有向无环结构**     | **参数：α, β, n, N**           | **人为构造图**        | **图分类**         |

## DAG模型

* [ ]  D-VAE  [https://github.com/muhanzhang/D-VAE](https://github.com/muhanzhang/D-VAE)
* [ ]  **DAG-attention**  [https://github.com/LUOyk1999/DAGformer](https://github.com/LUOyk1999/DAGformer)
* [ ]  **D-VAV-fast**
* [ ]  **S-VAE**
* [ ]  **DAGNN  **[ https://github.com/vthost/DAGNN](https://github.com/vthost/DAGNN)
* [ ]  **PACE  **[ https://github.com/zehao-dong/PACE](https://github.com/zehao-dong/PACE)
* [ ]  **Transformers over Directed Acyclic Graphs (自己找)**

计算时可以充分利用network的库，用nx=to_networkx（Date），Data=from_networkx(nx)来实现两者相互转换


| **模型**      | **发表会议**     | **核心特点**                                   | **GitHub**                                                                       |
| ------------- | ---------------- | ---------------------------------------------- | -------------------------------------------------------------------------------- |
| **D-VAE**     | **NeurIPS 2019** | **VAE 图生成, 支持DAG结构**                    | [https://github.com/muhanzhang/D-VAE](https://github.com/muhanzhang/D-VAE)       |
| **S-VAE**     | **-**            | **NLP中应用较多，与D-VAE对比研究**             | **-**                                                                            |
| **DAGNN**     | **ICLR 2021**    | **支持多跳传播但防止过平滑，使用残差信息聚合** | [https://github.com/vthost/DAGNN](https://github.com/vthost/DAGNN)               |
| **DAGformer** | **NeurIPS 2023** | **在DAG上引入Transformer机制**                 | [https://github.com/LUOyk1999/DAGformer](https://github.com/LUOyk1999/DAGformer) |
| **PACE**      | **-**            | **图压缩+编码**                                | **论文:**[https://arxiv.org/pdf/2203.10304](https://arxiv.org/pdf/2203.10304)    |

## DAG 下游任务

* [ ]  **token prediction task  (TOK)  (令牌预测)**
  * [ ]  **DAGNN [ https://github.com/vthost/DAGNN](https://github.com/vthost/DAGNN)**
  * [ ]  **PACE [ https://github.com/zehao-dong/PACE](https://github.com/zehao-dong/PACE)**
* [X]  **Link Prediction (LP) (链路预测)**
  * [X]  **DAGNN [ https://github.com/vthost/DAGNN](https://github.com/vthost/DAGNN)**
* [ ]  **Node Classification (节点分类)**
  * [ ]  DAG-attention [https://github.com/LUOyk1999/DAGformer](https://github.com/LUOyk1999/DAGformer)
* [ ]  **Graph Classification （图分类）**
  * [ ]  DAG-attention [https://github.com/LUOyk1999/DAGformer](https://github.com/LUOyk1999/DAGformer)
* [ ]  **Network Diffusion Estimation  （网络扩散估计）**
* [ ]  **Source Identification （源识别）**
* [ ]  Graph Regression  （图回归）
* [ ]  neural architecture search（NA）：自动设计神经网络架构
  * [ ]  **DAGNN [ https://github.com/vthost/DAGNN](https://github.com/vthost/DAGNN)**
  * [X]  **D-VAE [https://github.com/muhanzhang/D-VAE](https://github.com/muhanzhang/D-VAE)**
  * [ ]  DAG-attention [https://github.com/LUOyk1999/DAGformer](https://github.com/LUOyk1999/DAGformer)
  * [ ]  **PACE [ https://github.com/zehao-dong/PACE](https://github.com/zehao-dong/PACE)**
* [ ]  **BN（Bayesian Network）：从观测数据中学习底层贝叶斯网络的结构**
  * [ ]  **DAGNN [ https://github.com/vthost/DAGNN](https://github.com/vthost/DAGNN)**
  * [X]  **D-VAE [https://github.com/muhanzhang/D-VAE](https://github.com/muhanzhang/D-VAE)**
  * [ ]  **PACE [ https://github.com/zehao-dong/PACE](https://github.com/zehao-dong/PACE)**


| **论文**                                                    | **链接**                                 | **数据集**                                                                | **下游任务**                                                                | **模型**              | **代码链接**                                    | **分类**        |
| ----------------------------------------------------------- | ---------------------------------------- | ------------------------------------------------------------------------- | --------------------------------------------------------------------------- | --------------------- | ----------------------------------------------- | --------------- |
| **DAGNN(ICLR 2021)**                                        | [链接](https://arxiv.org/abs/2101.07965) | **OGBG-CODE, OGBG-CODE-15, NA, BN**                                       | **TOK (token prediction task), LP, NA, BN**                                 | **DAGNN**             | [链接](https://github.com/vthost/DAGNN)         | **DAG**         |
| **D-VAE(NeurIPS 2019)**                                     | [链接](https://arxiv.org/abs/1904.11088) | **NA, BN**                                                                | **NA, BN**                                                                  | **D-VAE (GRU)**       | [链接](https://github.com/muhanzhang/D-VAE)     | **DAG**         |
| **S-VAE**                                                   | [链接](https://arxiv.org/pdf/1511.06349) | **D-VAE中提及，有很多工作将他和D-VAE共同作为baseline，本身nlp方面的工作** |                                                                             |                       |                                                 |                 |
| **Transformers over Directed Acyclic Graphs(NeurIPS 2023)** | [链接](https://arxiv.org/abs/2210.13148) | **ogbg-code2, NA, Self-citation, Cora, Citeseer, Pubmed处理成DAG**        | **node classification, graph classification, NA**                           | **DAG-attention框架** | [链接](https://github.com/LUOyk1999/DAGformer)  | **DAG**         |
| **PACE**                                                    | [链接](https://arxiv.org/pdf/2203.10304) | **NA, BN, NAS101, NAS301, OGBG-CODE2**                                    | **NA, BN, TOK**                                                             | **PACE**              | [链接](https://github.com/zehao-dong/PACE)      | **DAG**         |
| **DAG-RNN**                                                 | [链接](https://arxiv.org/abs/1509.00552) | **cv领域，场景标注**                                                      |                                                                             | **DAG**               |                                                 |                 |
| **DAG-LSTM**                                                | [链接](https://arxiv.org/abs/1911.06904) | **Mizar, Holstep**                                                        |                                                                             | **DAG**               |                                                 |                 |
| **DAG-GNN**                                                 | [链接](https://arxiv.org/abs/1904.10098) | **数据集很奇怪，其他的dag工作都没有参考这篇文章**                       |                                                                             | **DAG**               |                                                 |                 |
| **DCN**                                                     | [链接](https://arxiv.org/abs/2405.03056) | **合成数据集**                                                            | **network diffusion estimation and source identification (图分类，图回归)** |                       | [链接](https://github.com/reysam93/dag_conv_nn) | **DAG（谱域）** |
