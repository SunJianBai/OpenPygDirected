
import sys
sys.path.append("../../")

from OpenPygDirected.task.SemiSupNodeCls import SemiSupNodeCls
from OpenPygDirected.config.Config import BaseConfig
import os

# 获取当前文件所在的路径
current_dir = os.path.dirname(os.path.abspath(__file__))
config = BaseConfig(root_dir=current_dir)
config.load_config_file("run_semisupnodecls.json")
task = SemiSupNodeCls(config)
# 单次跑
task.run()
# 或多次跑取平均
task.runs_norm()
