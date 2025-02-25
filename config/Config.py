import importlib.util
import os

class BaseConfig():
    def __init__(self, root_dir) -> None:
        self.param = None
        self.model_param = None
        self.task_param = None
        self.data_param = None
        self.root_dir = root_dir

    def load_config_file(self, conf_fname):
        """
        使用 Python 文件作为配置来源。
        conf_fname 为配置文件名 (如 'myconfig.py')，文件中需包含:
            model_param, task_param, data_param 这三个变量。
        """
        # 拼接绝对路径
        config_path = os.path.join(self.root_dir, conf_fname)

        # 动态加载 Python 配置模块
        spec = importlib.util.spec_from_file_location("dynamic_config", config_path)
        config_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(config_module)

        # 从加载好的模块中获取三个核心配置
        config_dict = config_module.config_dict

        # 将加载结果存储到对象属性中
        self.param = config_dict
        self.model_param = config_dict["model_param"]
        self.task_param = config_dict["task_param"]
        self.data_param = config_dict["data_param"]

    def __getitem__(self, key):
        if key in self.param:
            return self.param[key]
        else:
            raise KeyError(f"Key '{key}' not found in param")
