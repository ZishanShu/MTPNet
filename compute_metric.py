import os
import csv
import numpy as np
import argparse

# 设置命令行参数解析
def parse_args():
    parser = argparse.ArgumentParser(description="Calculate the average of the 6th row in average_results.csv files under Baseline folders.")
    parser.add_argument("--model", type=str, required=True, help="The specific Baseline folder to look for in each dataset")
    return parser.parse_args()

# 用来存储所有文件第6行的数值
values = []
headers = None

# 处理输入参数
args = parse_args()

# 遍历指定目录下的所有文件夹
for root, dirs, files in os.walk('result'):
    if args.model in dirs:  # 检查当前目录下是否有 args.model 文件夹
        csv_file_path = os.path.join(root, args.model, 'average_results.csv')
        if os.path.exists(csv_file_path):
            with open(csv_file_path, newline='', encoding='utf-8') as csvfile:
                reader = csv.reader(csvfile)
                rows = list(reader)
                
                if len(rows) >= 7:  # 确保文件至少有6行
                    # 提取第6行的数据，注意索引从0开始，所以第6行的索引是6
                    sixth_row = rows[6]
                    
                    # 提取列名（第一行通常是列名）
                    if headers is None:
                        headers = rows[0]
                    
                    # 如果第6行的数据是数字（可以转换为浮点数），就添加到列表中
                    try:
                        values.append([float(x) for x in sixth_row])
                    except ValueError:
                        print(f"Warning: Non-numeric data found in {csv_file_path}, skipping this line.")

# 计算第6行数值的平均值
if values:
    # 转换成numpy数组以便计算平均值
    values_array = np.array(values)
    avg_values = np.mean(values_array, axis=0)  # 计算每一列的平均值

    # 输出平均值，按照列名顺序
    print("Average of 6th row values across all datasets:")
    for header, avg_value in zip(headers, avg_values):
        print(f"{header}: {avg_value}")
else:
    print("No valid 6th row found in any of the files.")
