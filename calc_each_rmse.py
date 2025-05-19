import pandas as pd
import numpy as np
import ast

def parse_value(value):
    # 假设每个字符串是一个包含单个数值的列表，如 "[0.5]"
    parsed = ast.literal_eval(value)
    return float(parsed[0])  # 取列表中的第一个值

# 定义计算RMSE的函数
def calculate_rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

# 加载 CSV 文件
input_file = "ACE_result.csv"  # 替换为实际的 CSV 文件路径
output_file = "Ours_each_RMSE.csv"  # 保存的文件路径

# 读取数据
df = pd.read_csv(input_file)

# 确保 y_label 和 y_pred 是浮点数类型
df["y_label"] = df["y_label"].astype(float)
df["y_pred"] = df["y_pred"].apply(parse_value)
df["y_pred"] = df["y_pred"].astype(float)

# 按 dataset_name 分组计算 RMSE
results = []
for dataset, group in df.groupby("Dataset"):
    rmse = calculate_rmse(group["y_label"], group["y_pred"])
    results.append({"dataset": dataset, "method": "Ours", "cliff_rmse": rmse})

# 将结果保存到 DataFrame
results_df = pd.DataFrame(results)

# 保存到 CSV 文件
results_df.to_csv(output_file, index=False)