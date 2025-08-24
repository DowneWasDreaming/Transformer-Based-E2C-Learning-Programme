import torch
import torch.nn as nn
import math

# --------------------------------------------------------------------------------------
# 模块1: 位置编码 (Positional Encoding)
# Transformer模型本身不包含任何关于序列顺序的信息，因此我们需要明确地注入位置信息。
# --------------------------------------------------------------------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # 创建一个足够长的位置编码矩阵
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)

        # 使用sin/cos函数计算位置编码
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)

        # register_buffer会将其注册为模型的持久状态，但不会被视为模型参数（即不会被优化器更新）
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor, shape [seq_len, batch_size, d_model]
        """
        # 将词嵌入向量与位置编码相加
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)


# --------------------------------------------------------------------------------------
# 模块2: 完整的 Seq2Seq Transformer 模型
# 我们将使用 PyTorch 内置的高度优化的 nn.Transformer 模块
# --------------------------------------------------------------------------------------
class Seq2SeqTransformer(nn.Module):
    def __init__(self,
                 num_encoder_layers: int,
                 num_decoder_layers: int,
                 d_model: int,
                 nhead: int,
                 src_vocab_size: int,
                 tgt_vocab_size: int,
                 dim_feedforward: int = 2048,
                 dropout: float = 0.1):
        super().__init__()

        # --- 核心组件 ---
        # 1. 词嵌入层 (Source and Target)
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)

        # 2. 位置编码
        self.positional_encoding = PositionalEncoding(d_model, dropout)

        # 3. PyTorch内置的Transformer模块
        # batch_first=True 让输入/输出的形状为 (batch_size, seq_len, d_model)
        self.transformer = nn.Transformer(d_model=d_model,
                                          nhead=nhead,
                                          num_encoder_layers=num_encoder_layers,
                                          num_decoder_layers=num_decoder_layers,
                                          dim_feedforward=dim_feedforward,
                                          dropout=dropout,
                                          batch_first=True)

        # 4. 输出层 (Generator)
        # 将Decoder的输出映射回目标词汇表大小，以获得每个词的概率
        self.generator = nn.Linear(d_model, tgt_vocab_size)

        # 初始化模型权重
        self.init_weights()

    def init_weights(self):
        # 初始化权重可以帮助模型更好地收敛
        initrange = 0.1
        self.src_embedding.weight.data.uniform_(-initrange, initrange)
        self.tgt_embedding.weight.data.uniform_(-initrange, initrange)
        self.generator.bias.data.zero_()
        self.generator.weight.data.uniform_(-initrange, initrange)

    def forward(self,
                src: torch.Tensor,
                tgt: torch.Tensor,
                src_padding_mask: torch.Tensor,
                tgt_padding_mask: torch.Tensor,
                tgt_mask: torch.Tensor):
        """
        模型的前向传播
        Args:
            src: 源序列 (英文), shape [batch_size, src_len]
            tgt: 目标序列 (中文), shape [batch_size, tgt_len]
            src_padding_mask: 源序列的填充掩码, shape [batch_size, src_len]
            tgt_padding_mask: 目标序列的填充掩码, shape [batch_size, tgt_len]
            tgt_mask: 目标序列的后续掩码 (causal mask), shape [tgt_len, tgt_len]
        """
        # 1. 嵌入和位置编码
        # 注意: PyTorch的Transformer内部期望的形状是 (seq_len, batch_size, d_model)
        # 但由于我们设置了 batch_first=True，所以我们可以直接使用 (batch_size, seq_len, d_model)
        # 不过，为了加上位置编码，我们还是需要临时转换一下形状
        src_emb = self.positional_encoding(self.src_embedding(src).permute(1, 0, 2))
        tgt_emb = self.positional_encoding(self.tgt_embedding(tgt).permute(1, 0, 2))

        # 再次转换回 (batch_size, seq_len, d_model)
        src_emb = src_emb.permute(1, 0, 2)
        tgt_emb = tgt_emb.permute(1, 0, 2)

        # 2. 将所有数据送入Transformer
        # memory_key_padding_mask 是为了在Cross-Attention中忽略Encoder输出的padding部分
        output = self.transformer(src_emb, tgt_emb,
                                  src_key_padding_mask=src_padding_mask,
                                  tgt_key_padding_mask=tgt_padding_mask,
                                  memory_key_padding_mask=src_padding_mask,
                                  tgt_mask=tgt_mask)

        # 3. 通过输出层生成 logits
        return self.generator(output)

    def generate_square_subsequent_mask(self, sz: int, device: torch.device) -> torch.Tensor:
        """
        生成一个上三角矩阵的掩码，用于防止Decoder在预测时看到未来的词。
        这是实现自回归的关键。
        [[0., -inf, -inf],
         [0.,   0., -inf],
         [0.,   0.,   0.]]
        """
        mask = (torch.triu(torch.ones(sz, sz, device=device)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask