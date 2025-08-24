import pandas as pd

input_file = r'C:\Studies\MyWorks\Codec\codes\T2T\opus_en_zh_translation.csv'
output_file = r'C:\Studies\MyWorks\Codec\codes\T2T\opus_en_zh_translation.csv_cleaned.csv'

print(f"正在读取文件: {input_file}")
try:
    # 读取CSV
    df = pd.read_csv(input_file)

    # 记录原始行数
    original_rows = len(df)
    print(f"原始数据共有 {original_rows} 行。")

    # 删除'en'或'zh'列中任何包含空值的行
    df.dropna(subset=['en', 'zh'], inplace=True)

    # 记录清洗后的行数
    cleaned_rows = len(df)
    print(f"清洗后剩余 {cleaned_rows} 行。删除了 {original_rows - cleaned_rows} 行空值数据。")

    # 保存清洗后的文件
    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"已将干净的数据保存到: {output_file}")

except FileNotFoundError:
    print(f"错误：找不到文件 {input_file}")