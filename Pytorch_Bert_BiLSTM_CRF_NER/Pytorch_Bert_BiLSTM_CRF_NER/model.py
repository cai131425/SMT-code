import numpy as np
import torch.nn as nn
from config import *
from TorchCRF import CRF
import torch
from transformers import BertModel

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        # 定义词嵌入层，用于将输入的词汇ID映射到嵌入向量
        # VOCAB_SIZE: 词汇表的大小    EMBEDDING_DIM: 每个词汇的嵌入向量维度      WORD_PAD_ID: 用于填充的词汇ID
        # self.embed = nn.Embedding(VOCAB_SIZE, EMBEDDING_DIM, WORD_PAD_ID)
        self.bert = BertModel.from_pretrained(BERT_MODEL)
        # 定义双向LSTM层，用于从嵌入向量中提取特征
        # EMBEDDING_DIM: LSTM的输入维度，即词嵌入的维度。      HIDDEN_SIZE: LSTM的隐藏层维度
        # batch_first=True: 表示输入和输出的批次维度在第一个。  bidirectional=True: 双向LSTM，能捕捉到前后文信息
        self.lstm = nn.LSTM(
            EMBEDDING_DIM,
            HIDDEN_SIZE,
            batch_first=True,
            bidirectional=True,
        )
        # TARGET_SIZE: 输出标签的数量
        self.linear = nn.Linear(2 * HIDDEN_SIZE, TARGET_SIZE)
        # 定义条件随机场（CRF）层，用于序列标注任务
        # TARGET_SIZE: CRF层的标签空间大小。     batch_first=True: 表示输入和输出的批次维度在第一个
        self.crf = CRF(TARGET_SIZE, batch_first=True)

    # 用于计算LSTM层的特征
    def _get_lstm_feature(self, input, mask):
        # 通过嵌入层将输入的词汇ID转换为嵌入向量
        # out = self.embed(input)
        out = self.bert(input, mask)[0]
        # 通过LSTM层提取嵌入向量中的特征，忽略LSTM的隐状态输出
        out, _ = self.lstm(out)
        # 通过线性层将LSTM的输出转换为标签空间的得分
        return self.linear(out)

    def forward(self, input, mask):
        out = self._get_lstm_feature(input, mask)
        # 使用 CRF 层进行解码，输出最可能的标签序列
        return self.crf.decode(out, mask)

    def loss_fn(self, input, target, mask):
        y_pred = self._get_lstm_feature(input, mask)
        # 计算CRF层的负对数似然损失（取反），并取平均值
        return -self.crf.forward(y_pred, target, mask, reduction='mean')

if __name__ == '__main__':
    model = Model()
    input = torch.randint(0, 3000, (100, 50))
    pt = np.array(model(input, None))
    print(pt.shape)