import pandas as pd

def analyze_csv(file_path):
    try:
        # 读取CSV文件
        df = pd.read_csv(file_path)
        
        # 显示前5行数据
        print("\n数据预览:")
        print(df.head())
        
        # 数据基本信息
        print("\n数据基本信息:")
        print(df.info())
        
        # 统计数据量
        print("\n数据行数与列数:")
        print(df.shape)
        
        # 显示列名（表头）
        print("\n表头:")
        print(df.columns.tolist())
        
        print(df[-1].value_counts())

    
    except Exception as e:
        print("发生错误:", e)
    


# 示例用法
file_path = "dataset/epinions/raw/epinions.csv"  # 请替换为你的CSV文件路径
analyze_csv(file_path)
