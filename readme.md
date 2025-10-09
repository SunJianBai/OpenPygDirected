# OpenPygDirected

## 项目简介

OpenPygDirected 是一个面向有向图与有向无环图（DAG）任务的图机器学习开源框架，兼容 PyTorch Geometric (PyG) 生态，支持多种有向图/有向无环图数据集与模型，具备灵活的超参数配置、模块化预处理、实验自动化等特性，适用于图分类、节点分类、链路预测、图聚类等任务。

## 目录结构

```
OpenPygDirected/
├── __init__.py
├── 4.26 ~ 5.2.md         # 进展记录
├── CurProgress.md        # 当前进度
├── demoflow.py           # 理想化工作流示例
├── example_dag_*.py      # 各类DAG任务示例
├── example_dig_*.py      # 各类有向图任务示例
├── examplerag.py         # RAG示例
├── extractdata.py        # 数据提取脚本
├── logger.py             # 日志工具
├── main_graph.py         # 图级任务主入口
├── main_node.py          # 节点级任务主入口
├── print.py              # 打印工具
├── test.py               # 测试脚本
├── config/               # 配置相关
│   ├── Config.py         # 配置加载主类
│   ├── dag/ dig/         # 子配置
├── data/                 # 数据集加载与处理
│   ├── BaseDataset.py    # 数据集基类
│   ├── DirectedData.py   # 有向图数据集
│   ├── ...               # 多个数据集处理脚本
│   └── feature/          # 特征工程
├── dataset/              # 数据集文件夹（原始/处理后）
│   ├── MalNetTiny/ ...   # 多个子数据集
├── examples/             # 实验与配置示例
│   ├── confdict/         # 配置文件示例
│   ├── graphCls_main.py  # 图分类主脚本
│   └── semisupnodecls_main.py # 半监督节点分类主脚本
├── graphClustering/      # 图聚类相关
├── log/                  # 日志输出
├── logger/               # 详细日志分模块
├── model/                # 各类模型与预处理
│   ├── BaseModel.py      # 模型基类
│   ├── dagnn.py ...      # 多种有向图模型
├── results/              # 实验结果
├── task/                 # 任务定义
│   ├── GraphCls.py       # 图分类任务
│   ├── SemiSupNodeCls.py # 半监督节点分类
│   └── Basetask.py       # 任务基类
├── temtest/              # 临时测试
├── test/                 # 测试用例
└── utils/                # 工具函数
```

## 主要功能

- 兼容 PyTorch Geometric (PYG) 框架，支持其数据格式与生态
- 支持多种有向图/有向无环图数据集的加载与统一处理
- 支持 DAG-GNN、DAG数据集等有向无环图任务
- 灵活的 py 文件超参数配置，支持条件、注释、变量
- 集成 Ray Tune 等超参数自动调优框架
- 支持模块化预处理，便于扩展新模型/新特征
- 支持图分类、节点分类、链路预测、图聚类等多种任务
- 详细日志与结果输出，便于复现实验

## 安装与环境依赖

1. 推荐 Python 3.8+，建议使用虚拟环境
2. 安装 PyTorch、PyTorch Geometric 及相关依赖：

```bash
pip install torch torchvision torchaudio
pip install torch-geometric
# 其他依赖
pip install ray tqdm scikit-learn igraph
```

3. 若需 CUDA 支持，请根据显卡和 PyTorch 官网指引安装对应版本

## 快速开始

以 MalNetTiny 图分类任务为例：

1. 配置实验参数

编辑 `examples/confdict/config_MalNetTiny_runs_graphcls.py`，设置好 `config_dict` 字典（包含 task_param, model_param, data_param）。

2. 运行主脚本

```bash
cd examples
python graphCls_main.py
```

3. 查看日志与结果

日志与结果会输出到 `log/`、`results/` 等目录。

## 配置文件说明

所有实验参数均通过 py 文件配置，示例：

```python
config_dict = {
	"task_param": {"epochs": 100, "seed": 42},
	"model_param": {"hidden_dim": 64, "num_layers": 3},
	"data_param": {"dataset": "MalNetTiny"}
}
```

可在配置文件中使用变量、条件、注释等 Python 语法。

## 数据集说明

支持多种有向图/有向无环图数据集，统一封装为 PyG Data 格式，部分数据集支持自动下载。

数据集相关代码位于 `data/`、`dataset/` 文件夹。

## 主要模块说明

- `config/`：配置加载与管理
- `data/`：数据集加载、预处理、特征工程
- `dataset/`：原始/处理后数据集文件夹
- `model/`：模型定义、预处理、训练
- `task/`：任务定义（图分类、节点分类等）
- `examples/`：实验主脚本与配置
- `utils/`：通用工具函数

## 典型用法示例

### 1. 加载数据集并查看基本信息

```python
from data.BaseDataset import BaseDataset
dataset = BaseDataset(name="MalNetTiny")
print(len(dataset))
print(dataset[0])
```

### 2. 运行图分类任务

```python
from task.GraphCls import GraphCls
from config.Config import BaseConfig
config = BaseConfig(root_dir="examples/confdict", conf_file_name="config_MalNetTiny_runs_graphcls.py")
task = GraphCls(config)
task.run()
```

### 3. 超参数自动调优

```python
from ray import tune
# 参考 examples/confdict/config_MalNetTiny_tune_graphcls.py
# 直接运行主脚本即可自动调参
```


## 致谢

本项目参考并集成了 PyTorch Geometric、DAG-GNN、Ray Tune 等开源项目，感谢相关社区的贡献。
