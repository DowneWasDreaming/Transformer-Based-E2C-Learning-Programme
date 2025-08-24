from datasets import load_dataset

# 将 "opus_books" 替换为 "Helsinki-NLP/opus-100"
# 这个数据集支持 'en-zh' 配置
dataset = load_dataset("Helsinki-NLP/opus-100", "en-zh")

print("数据集加载成功！")
print(dataset['train'].cache_files)
print(dataset)
print("第一条样本:", dataset['train'][0])