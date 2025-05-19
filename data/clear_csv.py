import pandas as pd

# 加载CSV文件
input_csv = 'CYP3A4_saprot.csv'  # 输入文件路径
output_csv = 'CYP3A4_saprot.csv'  # 输出文件路径

# 读取CSV文件
df = pd.read_csv(input_csv)

# 去除 SMILES 列为空值的行
original_row_count = len(df)
df = df.dropna(subset=['SMILES'])
new_row_count = len(df)

# 统计去除了多少行
removed_rows = original_row_count - new_row_count

# 保存到新的CSV文件
df.to_csv(output_csv, index=False)

# 打印结果
print(f'已去除 {removed_rows} 行 SMILES 列为空值的记录，清理后的文件已保存为 {output_csv}')
