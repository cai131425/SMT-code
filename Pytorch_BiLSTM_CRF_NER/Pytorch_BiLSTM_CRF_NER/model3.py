from transformers import BertModel, BertTokenizer
import torch.nn as nn
from config import *
from TorchCRF import CRF
import torch

class Model(nn.Module):  # 修改类名为 Model
    def __init__(self):
        super().__init__()
        # 加载预训练的 BERT 模型
        self.bert = BertModel.from_pretrained('bert-base-uncased')  # 可以更换为其他 BERT 版本
        # 冻结 BERT 的参数（可选）
        # for param in self.bert.parameters():
        #     param.requires_grad = False

        # 使用 BERT 输出的 hidden state，维度为 768
        BERT_HIDDEN_SIZE = self.bert.config.hidden_size
        # 定义一个线性层将 BERT 的输出特征映射到 CRF 的标签空间
        self.linear = nn.Linear(BERT_HIDDEN_SIZE, TARGET_SIZE)
        self.crf = CRF(TARGET_SIZE, batch_first=True)

    # 用于计算特征
    def _get_bert_feature(self, input_ids, attention_mask):
        # 获取 BERT 的输出 (最后一层的 hidden states)
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        # 只取最后一层隐状态
        last_hidden_state = out.last_hidden_state
        # 映射到标签空间
        return self.linear(last_hidden_state)

    def forward(self, input_ids, attention_mask):
        features = self._get_bert_feature(input_ids, attention_mask)
        # 使用 CRF 层进行解码，输出最可能的标签序列
        return self.crf.decode(features, attention_mask)

    def loss_fn(self, input_ids, target, attention_mask):
        y_pred = self._get_bert_feature(input_ids, attention_mask)
        # 计算 CRF 层的损失
        return -self.crf.forward(y_pred, target, attention_mask, reduction='mean')

