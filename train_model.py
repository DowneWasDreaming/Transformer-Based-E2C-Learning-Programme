import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from datasets import load_from_disk
from model import Seq2SeqTransformer  # 从我们刚刚创建的文件中导入模型
from tqdm import tqdm

# --- 1. 设置超参数和设备 ---
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {DEVICE}")

# 假设你的分词器词汇表大小 (需要根据你的实际情况修改)
# 通常可以从 tokenizer.vocab_size 获取
SRC_VOCAB_SIZE = 30522  # e.g., for bert-base-cased
TGT_VOCAB_SIZE = 21128  # e.g., for bert-base-chinese
PAD_ID = 0  # 你的填充ID

# 模型超参数
D_MODEL = 512  # 模型的维度 (Embedding size)
NHEAD = 8  # 多头注意力的头数
NUM_ENCODER_LAYERS = 6
NUM_DECODER_LAYERS = 6
DIM_FEEDFORWARD = 2048
DROPOUT = 0.1

# 训练超参数
BATCH_SIZE = 16
EPOCHS = 5

# --- 2. 加载数据 ---
processed_dataset_path = "tokenized_translation_dataset"
print(f"从 '{processed_dataset_path}' 加载数据集...")
tokenized_dataset = load_from_disk(processed_dataset_path)

columns_to_return = ['en_input_ids', 'en_attention_mask', 'zh_input_ids', 'zh_attention_mask']
tokenized_dataset.set_format(type='torch', columns=columns_to_return)

train_loader = DataLoader(tokenized_dataset, batch_size=BATCH_SIZE, shuffle=True)
print("DataLoader 创建成功！")

# --- 3. 实例化模型、损失函数和优化器 ---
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

# 损失函数：交叉熵损失
# ignore_index=PAD_ID 是关键！它告诉损失函数在计算时忽略所有填充位。
loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_ID)

# 优化器
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, betas=(0.9, 0.98), eps=1e-9)

# --- 4. 训练循环 ---
print("开始训练...")
for epoch in range(EPOCHS):
    model.train()  # 设置为训练模式
    total_loss = 0

    iterator = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}", unit="batch")
    for batch in iterator:
        # 将数据移动到指定设备
        src = batch['en_input_ids'].to(DEVICE)
        tgt = batch['zh_input_ids'].to(DEVICE)
        src_padding_mask = (batch['en_attention_mask'] == 0).to(DEVICE)  # True的地方是padding
        tgt_padding_mask = (batch['zh_attention_mask'] == 0).to(DEVICE)

        # ----------------- 关键步骤：为自回归准备输入和目标 -----------------
        # Decoder的输入应该是目标序列去掉最后一个词 (e.g., "<s> 我 爱 你")
        tgt_input = tgt[:, :-1]
        tgt_padding_mask = tgt_padding_mask[:, :-1]

        # 模型的期望输出应该是目标序列去掉第一个词 (e.g., "我 爱 你 </s>")
        tgt_output = tgt[:, 1:]

        # 创建Decoder的后续掩码 (Causal Mask)
        tgt_seq_len = tgt_input.size(1)
        tgt_mask = model.generate_square_subsequent_mask(tgt_seq_len, DEVICE)
        # --------------------------------------------------------------------

        # 前向传播
        logits = model(src, tgt_input, src_padding_mask, tgt_padding_mask, tgt_mask)

        # 计算损失
        optimizer.zero_grad()
        # CrossEntropyLoss 期望的输入形状是 (N, C) 和 (N)
        # 所以我们需要把 logits 和 tgt_output 拉平
        loss = loss_fn(logits.reshape(-1, logits.shape[-1]), tgt_output.reshape(-1))

        # 反向传播和参数更新
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch + 1}/{EPOCHS}, Loss: {avg_loss:.4f}")
    torch.save(model.state_dict(), f"model_epoch_{epoch + 1}.pth")

print("训练完成！")