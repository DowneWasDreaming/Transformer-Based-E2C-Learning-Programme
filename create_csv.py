import os
import pandas as pd
from datasets import load_dataset
from tqdm import tqdm

# --- 配置 ---
DATASET_NAME = "Helsinki-NLP/opus-100"
CONFIG_NAME = "en-zh"
OUTPUT_CSV_FILE = "opus_en_zh_translation.csv"  # 输出的CSV文件名


def convert_dataset_to_csv():
    """
    加载Hugging Face数据集，将其转换为Pandas DataFrame，并保存为CSV文件。
    """
    print(f"准备加载数据集 '{DATASET_NAME}' (配置: {CONFIG_NAME})...")
    print("提示：第一次运行时，下载和处理数据需要较长时间，请耐心等待。")
    print("如果下载缓慢，请确保已在终端设置好代理。")

    try:
        # 1. 加载数据集
        # 后续再次运行时，它会直接从本地缓存加载，速度会非常快。
        dataset = load_dataset(DATASET_NAME, CONFIG_NAME, split='train')

        print("\n数据集加载成功！开始转换为Pandas DataFrame...")

        # 2. 将Hugging Face Dataset对象转换为Pandas DataFrame
        # .to_pandas() 方法可以很方便地进行转换
        df = dataset.to_pandas()

        print(f"已转换为DataFrame，总计 {len(df)} 条数据。")
        print("原始数据结构预览:")
        print(df.head())

        print("\n正在提取和整理中英文列...")

        # 3. 数据是嵌套的，我们需要将其展平
        # 原始列名为 'translation'，其内容为 {'en': '...', 'zh': '...'}
        # 我们要提取出 'en' 和 'zh' 作为独立的列

        # 使用tqdm来显示处理进度条
        tqdm.pandas(desc="Extracting sentences")

        df['en'] = df['translation'].progress_apply(lambda x: x['en'])
        df['zh'] = df['translation'].progress_apply(lambda x: x['zh'])

        # 4. 只保留我们需要的 'en' 和 'zh' 列
        final_df = df[['en', 'zh']]

        print("\n数据整理完毕，准备写入CSV文件...")

        # 5. 保存为CSV文件
        # 使用 index=False 来避免写入Pandas的行索引号
        # 使用 encoding='utf-8-sig' 来确保中文字符在Excel中能被正确识别
        final_df.to_csv(OUTPUT_CSV_FILE, index=False, encoding='utf-8-sig')

        print("\n🎉 成功！")
        print(f"所有数据已保存到当前目录下的 '{OUTPUT_CSV_FILE}' 文件中。")
        print(f"文件路径: {os.path.abspath(OUTPUT_CSV_FILE)}")

    except Exception as e:
        print(f"\n处理过程中发生错误: {e}")
        print("请检查网络连接、代理设置或磁盘空间。")


if __name__ == "__main__":
    convert_dataset_to_csv()