# import numpy as np
# import torch.nn as nn
# from config import VOCAB_SIZE, EMBEDDING_DIM, HIDDEN_SIZE, TARGET_SIZE, WORD_PAD_ID
# from torchcrf import CRF
# import torch
#
# class Model(nn.Module):
#     def __init__(self):
#         super().__init__()
#         # 定义词嵌入层，用于将输入的词汇ID映射到嵌入向量
#         self.embed = nn.Embedding(VOCAB_SIZE, EMBEDDING_DIM, padding_idx=WORD_PAD_ID)
#         # 定义单向LSTM层
#         self.lstm = nn.LSTM(
#             EMBEDDING_DIM,
#             HIDDEN_SIZE,
#             batch_first=True,
#             bidirectional=False,  # 单向 LSTM
#         )
#         # 定义线性层，将 LSTM 输出映射到标签空间
#         self.linear = nn.Linear(HIDDEN_SIZE, TARGET_SIZE)
#         # 定义 CRF 层
#         self.crf = CRF(TARGET_SIZE, batch_first=True)
#
#     # 用于计算LSTM层的特征
#     def _get_lstm_feature(self, input):
#         # 将输入索引转换为嵌入向量
#         out = self.embed(input)
#         # 提取 LSTM 特征
#         out, _ = self.lstm(out)
#         # 映射到标签空间
#         return self.linear(out)
#
#     def forward(self, input, mask):
#         # 提取特征并解码最优路径
#         out = self._get_lstm_feature(input)
#         return self.crf.decode(out, mask)
#
#     def loss_fn(self, input, target, mask):
#         # 提取特征并计算 CRF 的负对数似然损失
#         y_pred = self._get_lstm_feature(input)
#         return -self.crf(y_pred, target, mask, reduction='mean')
#
# if __name__ == '__main__':
#     # 模型参数（根据 config 或手动定义）
#     VOCAB_SIZE = 1651  # 假设词汇表大小为 3000
#     EMBEDDING_DIM = 128  # 词嵌入维度
#     HIDDEN_SIZE = 256  # LSTM 隐藏层维度
#     TARGET_SIZE = 5  # 标签数量
#     WORD_PAD_ID = 0  # 填充值索引
#
#     # 初始化模型
#     model = Model()
#
#     # 测试输入数据
#     batch_size, seq_len = 100, 50  # 批量大小和序列长度
#     input = torch.randint(0, VOCAB_SIZE, (batch_size, seq_len))  # 随机生成合法索引
#     mask = torch.ones((batch_size, seq_len), dtype=torch.bool)  # 假设所有时间步都有效
#
#     try:
#         # 模拟模型前向传播
#         output = model(input, mask)
#         print("Decoded output shape:", len(output), len(output[0]))  # 每个序列的长度应与输入一致
#     except Exception as e:
#         print("Error during forward pass:", e)
#
#     # 检查损失函数计算
#     try:
#         target = torch.randint(0, TARGET_SIZE, (batch_size, seq_len))  # 随机生成目标标签
#         loss = model.loss_fn(input, target, mask)
#         print("Loss:", loss.item())
#     except Exception as e:
#         print("Error during loss calculation:", e)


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


















