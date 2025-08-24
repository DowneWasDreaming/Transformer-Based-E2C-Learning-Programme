import torch
from transformers import BertTokenizer

# 从你提供的 model.py 文件中导入 Seq2SeqTransformer 类
from model import Seq2SeqTransformer


def translate(model: Seq2SeqTransformer,
              tokenizer_en: BertTokenizer,
              tokenizer_zh: BertTokenizer,
              src_sentence: str,
              max_len: int = 128,
              device: torch.device = torch.device('cpu')):
    """
    使用训练好的模型对单个句子进行翻译（贪心解码）

    Args:
        model (Seq2SeqTransformer): 训练好的模型实例.
        tokenizer_en (BertTokenizer): 用于英文源语言的分词器.
        tokenizer_zh (BertTokenizer): 用于中文目标语言的分词器.
        src_sentence (str): 需要翻译的源语言（英文）句子.
        max_len (int): 生成句子的最大长度.
        device (torch.device): 运行模型的设备 (cpu or cuda).

    Returns:
        str: 翻译后的目标语言（中文）句子.
    """
    # 1. 将模型切换到评估模式
    model.eval()

    # 2. 使用【英文分词器】对源句子进行分词、添加特殊token并转换为ID
    src_tokens = tokenizer_en.encode(src_sentence, add_special_tokens=True)

    # 3. 转换为Tensor，并增加一个batch维度 -> [1, src_len]
    src = torch.LongTensor(src_tokens).unsqueeze(0).to(device)

    # 4. 创建源序列的padding mask
    src_padding_mask = (src == tokenizer_en.pad_token_id).to(device)

    # 5. 开始贪心解码 (Greedy Decoding)
    # 解码器的初始输入是【中文分词器】的起始符 [CLS]
    tgt_tokens = [tokenizer_zh.cls_token_id]

    for i in range(max_len - 1):
        # 将当前已生成的目标序列转换为Tensor
        tgt = torch.LongTensor(tgt_tokens).unsqueeze(0).to(device)

        # 创建目标序列的padding mask (使用中文分词器的 pad_token_id)
        tgt_padding_mask = (tgt == tokenizer_zh.pad_token_id).to(device)

        # 创建目标序列的后续掩码 (causal mask)
        tgt_len = tgt.size(1)
        tgt_mask = model.generate_square_subsequent_mask(tgt_len, device)

        # 6. 模型前向传播
        with torch.no_grad():
            output = model(src=src,
                           tgt=tgt,
                           src_padding_mask=src_padding_mask,
                           tgt_padding_mask=tgt_padding_mask,
                           tgt_mask=tgt_mask)

        # 7. 获取下一个词的预测
        next_token_logits = output[:, -1, :]
        next_token_id = next_token_logits.argmax(1).item()

        # 8. 将预测的词ID添加到已生成的目标序列中
        tgt_tokens.append(next_token_id)

        # 9. 如果预测的词是【中文分词器】的 [SEP] 结束符，则解码过程结束
        if next_token_id == tokenizer_zh.sep_token_id:
            break

    # 10. 使用【中文分词器】将目标序列的ID转换回文本
    translated_tokens = tokenizer_zh.convert_ids_to_tokens(tgt_tokens[1:])
    translated_sentence = tokenizer_zh.convert_tokens_to_string(translated_tokens)

    return translated_sentence.replace(' ', '')


# ======================================================================================
# 主程序入口
# ======================================================================================
if __name__ == '__main__':
    # --- 1. 用户配置区 (请务必修改以下参数) ---
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    MODEL_PATH = r'C:\Studies\MyWorks\Codec\codes\T2T\model_epoch_5.pth'  # <--- 修改为你的模型权重文件路径

    # 【修改点】分别加载英文和中文的分词器
    TOKENIZER_PATH_EN = "bert-base-cased"
    TOKENIZER_PATH_ZH = "bert-base-chinese"
    print(f"正在加载英文分词器: {TOKENIZER_PATH_EN}")
    tokenizer_en = BertTokenizer.from_pretrained(TOKENIZER_PATH_EN)
    print(f"正在加载中文分词器: {TOKENIZER_PATH_ZH}")
    tokenizer_zh = BertTokenizer.from_pretrained(TOKENIZER_PATH_ZH)

    # 【修改点】根据各自的分词器设置词汇表大小
    SRC_VOCAB_SIZE = 30522  # e.g., for bert-base-cased
    TGT_VOCAB_SIZE = 21128  # e.g., for bert-base-chinese

    # 模型超参数 (必须与你训练时保存的模型参数完全一致)
    D_MODEL = 512  # 模型的维度 (Embedding size)
    NHEAD = 8  # 多头注意力的头数
    NUM_ENCODER_LAYERS = 6
    NUM_DECODER_LAYERS = 6
    DIM_FEEDFORWARD = 2048
    DROPOUT = 0.1

    # --- 2. 初始化模型并加载权重 ---
    print("正在初始化模型...")
    model = Seq2SeqTransformer(
        num_encoder_layers=NUM_ENCODER_LAYERS,
        num_decoder_layers=NUM_DECODER_LAYERS,
        d_model=D_MODEL,
        nhead=NHEAD,
        src_vocab_size=SRC_VOCAB_SIZE,
        tgt_vocab_size=TGT_VOCAB_SIZE,
        dim_feedforward=DIM_FEEDFORWARD,
        dropout=DROPOUT
    ).to(DEVICE)
    model.to(DEVICE)

    try:
        print(f"正在从 '{MODEL_PATH}' 加载模型权重...")
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    except FileNotFoundError:
        print(f"错误: 模型文件未在 '{MODEL_PATH}' 找到。")
        print("请确保你已训练模型并将权重保存在正确路径，或修改 'MODEL_PATH' 变量。")
        exit()
    except Exception as e:
        print(f"加载模型权重时发生错误: {e}")
        print("请仔细检查上面定义的模型超参数是否与你保存的权重文件完全匹配。")
        exit()

    print("模型加载成功！")

    # --- 3. 进行翻译 ---
    # --- 修改为你想翻译的英文句子
    input_sentence = "please, give me a cup of coffee"

    print("-" * 30)
    print(f"原文 (英文): {input_sentence}")

    # 【修改点】调用翻译函数时，传入两个分词器
    translated_sentence = translate(model=model,
                                    tokenizer_en=tokenizer_en,
                                    tokenizer_zh=tokenizer_zh,
                                    src_sentence=input_sentence,
                                    device=DEVICE)

    print(f"译文 (中文): {translated_sentence}")
    print("-" * 30)