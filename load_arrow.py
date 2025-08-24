import torch
from torch.utils.data import DataLoader
from datasets import load_from_disk
import time

# --- 1. 加载预处理好的数据集 ---
# 指定你之前保存数据集的文件夹路径
processed_dataset_path = "tokenized_translation_dataset"

print(f"正在从磁盘 '{processed_dataset_path}' 加载数据集...")
start_time = time.time()

# load_from_disk 会光速加载数据，因为它使用了内存映射
# 无论你的数据集是1GB还是100GB，这一步都几乎是瞬间完成
try:
    tokenized_dataset = load_from_disk(processed_dataset_path)
except FileNotFoundError:
    print("错误：找不到已处理的数据集！请先运行 preprocess_for_training.py 脚本。")
    exit()

load_time = time.time() - start_time
print(f"数据集加载完毕！耗时: {load_time:.4f} 秒")
print("数据集信息:", tokenized_dataset)

# --- 2. 设置数据集格式为 PyTorch Tensors ---
# 这是关键一步！它告诉数据集在被访问时，应该返回 torch.Tensor 对象，
# 而不是普通的 Python 列表或 NumPy 数组。
columns_to_return = [
    'en_input_ids', 'en_attention_mask',
    'zh_input_ids', 'zh_attention_mask'
]
tokenized_dataset.set_format(type='torch', columns=columns_to_return)

print("\n已将数据集格式设置为 PyTorch Tensors。")

# --- 3. 创建 DataLoader ---
# 现在，你可以像对待一个标准的 PyTorch Dataset 对象一样，
# 将它直接传递给 DataLoader。
# 注意：因为我们在预处理时已经将所有样本填充/截断到了相同长度，
# 所以这里不再需要自定义的 collate_fn 来处理填充了！
batch_size = 8  # 你可以根据你的显存大小来调整
train_loader = DataLoader(
    tokenized_dataset,
    batch_size=batch_size,
    shuffle=True  # 在训练时通常需要打乱数据
)

print(f"DataLoader 创建成功！Batch Size: {batch_size}")

# --- 4. 迭代 DataLoader 并检查输出 ---
print("\n--- 开始从 DataLoader 中取出一个批次的数据进行检查 ---")

# 从 DataLoader 中获取一个批次的数据
# iter() 和 next() 是标准的 Python 方法，用于从迭代器中获取元素
try:
    first_batch = next(iter(train_loader))

    # 检查批次数据的类型和形状
    print("批次数据类型:", type(first_batch))
    print("批次包含的键:", first_batch.keys())

    # 取出英文数据并检查
    en_ids = first_batch['en_input_ids']
    en_mask = first_batch['en_attention_mask']
    print("\n英文 'input_ids' 的形状:", en_ids.shape)
    print("英文 'input_ids' 的数据类型:", en_ids.dtype)
    print("英文 'attention_mask' 的形状:", en_mask.shape)

    # 取出中文数据并检查
    zh_ids = first_batch['zh_input_ids']
    zh_mask = first_batch['zh_attention_mask']
    print("\n中文 'input_ids' 的形状:", zh_ids.shape)
    print("中文 'attention_mask' 的形状:", zh_mask.shape)

    print("\n太棒了！现在你可以将这个 'batch' 字典直接喂给你的模型了。")
    # 示例： output = your_model(**first_batch)

except StopIteration:
    print("错误：DataLoader 为空，请检查你的数据集是否正确生成。")