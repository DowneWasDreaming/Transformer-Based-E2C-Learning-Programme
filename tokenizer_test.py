from transformers import BertTokenizer

# 加载预训练好的中文BERT模型的分词器
tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')

# 我们的示例文本
text = "分词器是什么东西？"
# text = "what is a tokenizer?"

# 1. 分词 (Tokenize)
tokens = tokenizer.tokenize(text)
print(f"分词后的词元 (Tokens): {tokens}")

# 2. 将词元转换为ID (Convert tokens to IDs)
ids = tokenizer.convert_tokens_to_ids(tokens)
print(f"转换后的ID: {ids}")

# 3. 一步到位，直接编码 (Encode)
# 这会同时完成分词和ID转换，并加上模型需要的特殊标记（如[CLS], [SEP]）
encoded_input = tokenizer(text)
print(f"完整编码结果: {encoded_input}")
print(f"包含特殊标记的ID序列: {encoded_input['input_ids']}")