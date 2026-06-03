# LSTM+crf
import torch
import torch.nn as nn
from torchcrf import CRF
from config import VOCAB_SIZE, EMBEDDING_DIM, HIDDEN_SIZE, TARGET_SIZE, WORD_PAD_ID


class Model(nn.Module):  # 确保类名是 'Model'
    def __init__(self):
        super().__init__()
        # 定义词嵌入层，用于将输入的词汇ID映射到嵌入向量
        self.embed = nn.Embedding(VOCAB_SIZE, EMBEDDING_DIM, padding_idx=WORD_PAD_ID)

        # 定义单向LSTM层
        self.lstm = nn.LSTM(
            EMBEDDING_DIM,  # 输入维度
            HIDDEN_SIZE,  # 隐藏层维度
            batch_first=True,
            bidirectional=False  # 单向 LSTM
        )

        # 定义线性层，将 LSTM 输出映射到标签空间
        self.linear = nn.Linear(HIDDEN_SIZE, TARGET_SIZE)

        # 定义 CRF 层
        self.crf = CRF(TARGET_SIZE, batch_first=True)

    # 用于计算LSTM层的特征
    def _get_lstm_feature(self, input):
        # 将输入索引转换为嵌入向量
        out = self.embed(input)

        # 提取 LSTM 特征
        out, _ = self.lstm(out)

        # 映射到标签空间
        return self.linear(out)

    def forward(self, input, mask):
        # 提取特征并解码最优路径
        out = self._get_lstm_feature(input)
        return self.crf.decode(out, mask)

    def loss_fn(self, input, target, mask):
        # 提取特征并计算 CRF 的负对数似然损失
        y_pred = self._get_lstm_feature(input)
        return -self.crf(y_pred, target, mask, reduction='mean')


















