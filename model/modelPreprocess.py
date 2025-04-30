import json

def modelRelPreProcessSaveNameGener(d):
    """提取字典d中preprocess键下的列表中包含的所有键,以及这些键在d中对应的值,
    生成文件名字符串

    Args:
        d (_type_): _description_
    """
    def transform_string(input_string):
        # 删除双引号
        str1 = input_string.replace('\"', '').replace('\'', '')
        # 将冒号替换为短横线
        str1 = str1.replace(':', '-')

        return str1

    model_preprocess_args_list = d
    # 构造新的与模型预处理参数相关的要保存的参数
    preprocess_dict = {}
    for argvar in model_preprocess_args_list:
        key, value = argvar, d[argvar]
        preprocess_dict[key] = value
    d_str = json.dumps(preprocess_dict)
    out_str = transform_string(d_str)
    return out_str