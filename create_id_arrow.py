from transformers import BertTokenizer
from datasets import load_dataset

# --- 1. 定义常量和加载分词器 ---
SRC_LANG = "en"
TGT_LANG = "zh"
MODEL_CKPT_EN = "bert-base-cased"
MODEL_CKPT_ZH = "bert-base-chinese"
MAX_LENGTH = 128  # 设定一个最大长度，用于截断

tokenizer_en = BertTokenizer.from_pretrained(MODEL_CKPT_EN)
tokenizer_zh = BertTokenizer.from_pretrained(MODEL_CKPT_ZH)

# --- 2. 加载你的CSV文件 ---
# load_dataset 会自动将CSV加载成一个Dataset对象
raw_dataset = load_dataset('csv', data_files=r'C:\Studies\MyWorks\Codec\codes\T2T\opus_en_zh_translation_cleaned.csv')
# datasets默认会有一个'train'分割，我们直接用它
split = 'train'

print(raw_dataset)
'''
DatasetDict({
    train: Dataset({
        features: ['en', 'zh'],
        num_rows: 1000000
    })
})
'''

print(f"数据集加载成功！包含的列: {raw_dataset[split].column_names}")
print(raw_dataset[split].features)
print(raw_dataset[split].num_rows)
print("第一条样本:", raw_dataset[split][0])
'''
数据集加载成功！包含的列: ['en', 'zh']
{'en': Value('string'), 'zh': Value('string')}
1000000
第一条样本: {'en': 'Sixty-first session', 'zh': '第六十一届会议'}
'''

# --- 3. 定义分词处理函数 ---
def tokenize_function(examples):
    # 注意：.map() 会批量处理，所以 `examples[SRC_LANG]` 是一个句子列表

    # 对英文源文本进行分词
    # padding='max_length' -> 填充到最大长度
    # truncation=True -> 截断超过最大长度的序列
    en_inputs = tokenizer_en(
        examples[SRC_LANG],
        padding='max_length',
        truncation=True,
        max_length=MAX_LENGTH
    )

    # 对中文目标文本进行分词
    zh_inputs = tokenizer_zh(
        examples[TGT_LANG],
        padding='max_length',
        truncation=True,
        max_length=MAX_LENGTH
    )

    # 返回一个字典，key会成为新的列名
    # 我们加上前缀以区分中英文
    return {
        f"{SRC_LANG}_input_ids": en_inputs["input_ids"],
        f"{SRC_LANG}_attention_mask": en_inputs["attention_mask"],
        f"{TGT_LANG}_input_ids": zh_inputs["input_ids"],
        f"{TGT_LANG}_attention_mask": zh_inputs["attention_mask"],
    }


# --- 4. 应用分词函数 ---
# batched=True 让我们的函数可以一次性处理一批数据，速度更快
# remove_columns 会删除不再需要的原始文本列
'''
把你定义的处理函数（tokenize_function）应用到数据集的每一个样本上，然后返回一个全新的、处理过的数据集。
batched=False (默认)：就像流水线上一次只传送一个物件。机器人处理完一个，下一个才来。
remove_columns=[SRC_LANG, TGT_LANG]: 流水线末尾的“回收站”。
我们的 tokenize_function 接收原始的文本列（en, zh），然后生产出了新的 input_ids, attention_mask 等列。
原始的文本列对于模型训练来说已经没用了，留着占地方。这个参数就是告诉流水线：“处理完毕后，
请把原始的 'en' 和 'zh' 这两列扔掉，我们只保留新的加工成品。”
'''
tokenized_dataset = raw_dataset[split].map(
    tokenize_function,
    batched=True,
    remove_columns=[SRC_LANG, TGT_LANG]
)

# --- 5. 保存处理好的数据集到磁盘 ---
# 这会创建一个文件夹，里面是高效的Arrow文件和元数据
output_dir = "tokenized_translation_dataset"
tokenized_dataset.save_to_disk(output_dir)

print(f"处理完成！高效的数据集已保存到 '{output_dir}'")
print("\n数据集信息:")
print(tokenized_dataset)
print("\n第一条样本:")
print(tokenized_dataset[0])