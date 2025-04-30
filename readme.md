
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
```
./OpenPygDirected/
├── config
│   ├── Config.py
│   └── __init__.py
├── data
│   ├── BaseDataset.py
│   ├── DirectedData.py
│   ├── feature
│   │   ├── dirDegree.py
│   │   └── __init__.py
│   ├── __init__.py
│   └── split
├── dataset
│   ├── DASBM_GraphCls
│   │   ├── data
│   │   ├── dataset.py
│   │   └── data_util
│   ├── __init__.py
│   ├── MalNetTiny
│   │   ├── data
│   │   └── maldataset.py
│   └── webkb
│       └── cornell
├── examples
│   ├── confdict
│   │   ├── config_DASBM_runs_graphcls.py
│   │   ├── config_MalNetTiny_runs_graphcls.py
│   │   └── config_MalNetTiny_tune_graphcls.py
│   ├── graphCls_main.py
│   ├── maintune.log
│   ├── run_semisupnodecls.json
│   └── semisupnodecls_main.py
├── __init__.py
├── model
│   ├── BaseModel.py
│   ├── dagnn
│   │   ├── dagnnPreprocessor.py
│   │   └── dagnn.py
│   ├── dirgnn
│   │   ├── __init__.py
│   │   └── src
│   ├── get_model.py
│   ├── __init__.py
│   └── modelPreprocess.py
├── readme.md
├── task
│   ├── GraphCls.py
│   ├── __init__.py
│   ├── SemiSupNodeCls.py
│   └── Task.py
├── temtest
│   └── MalNetTiny.py
└── utils
    ├── deterministic.py
    ├── __init__.py
    └── tuneparamparse.py
```

基本结构如上，以MalNetTiny实验为例说明各个模块的用法：
task/目录下的Task.py中的BaseTask是下游任务的基类，展示了基类需要实现的接口。
GraphCls.py中的GraphCls是继承于BaseTask的具体下游任务类，代表图分类任务的实现。

## config配置文件使用

GraphCls类根据配置文件字典config_parameter,config/Config.py中的BaseConfig类是一个字典的包装器，用于动态导入一个py文件，并且将其中的config_dict作为配置字典，其访问方式和普通字典相同。
初始化时指定要导入的py配置文件路径即可。
配置文件示例包括：
dgbenchmark/OpenPygDirected/examples/confdict/config_MalNetTiny_tune_graphcls.py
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
```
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