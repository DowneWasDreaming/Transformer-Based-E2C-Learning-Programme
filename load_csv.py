import pandas as pd
import time
import os

# --- 配置 ---
# 请确保这个CSV文件和你的Python脚本在同一个文件夹下
# 否则，你需要提供文件的完整路径
CSV_FILE_PATH = "opus_en_zh_translation.csv"


def load_and_use_csv():
    """
    加载CSV文件并演示如何使用它。
    """
    print(f"准备从 '{CSV_FILE_PATH}' 文件中加载数据...")

    # 检查文件是否存在
    if not os.path.exists(CSV_FILE_PATH):
        print(f"错误：文件 '{CSV_FILE_PATH}' 不存在！")
        print("请先运行之前的 convert_to_csv.py 脚本来生成该文件。")
        return

    # 记录开始时间
    start_time = time.time()

    # 1. 使用 Pandas 加载 CSV 文件
    # 这会将整个CSV文件的内容读入内存中的一个DataFrame对象
    df = pd.read_csv(CSV_FILE_PATH)

    # 记录结束时间
    end_time = time.time()
    duration = end_time - start_time

    print(f"\nCSV文件加载完毕！耗时: {duration:.4f} 秒")
    print("-" * 30)

    # 2. 查看数据基本信息
    print("数据的基本信息：")
    # .shape 属性显示 (行数, 列数)
    print(f"  - 形状 (行, 列): {df.shape}")
    # .info() 显示更详细的信息，包括内存占用
    print("  - 详细信息 (包括内存占用):")
    df.info(memory_usage='deep')

    print("\n数据预览 (前5行):")
    # .head() 显示前5行数据
    print(df.head())
    print("-" * 30)

    # 3. 访问单条数据
    # 使用 .iloc 按行号索引 (从0开始)
    print("访问单条数据 (例如第 100 行):")
    sample_row_index = 99
    if len(df) > sample_row_index:
        sample_row = df.iloc[sample_row_index]
        english_sentence = sample_row['en']
        chinese_sentence = sample_row['zh']
        print(f"  - 英文: {english_sentence}")
        print(f"  - 中文: {chinese_sentence}")
    print("-" * 30)

    # 4. 遍历数据
    # 使用 .iterrows() 可以遍历每一行，但速度较慢，这里只演示前5行
    print("遍历数据 (演示前5行):")
    for index, row in df.head().iterrows():
        print(f"  第 {index + 1} 行 -> 英文: {row['en']}, 中文: {row['zh']}")
    print("-" * 30)


if __name__ == "__main__":
    load_and_use_csv()