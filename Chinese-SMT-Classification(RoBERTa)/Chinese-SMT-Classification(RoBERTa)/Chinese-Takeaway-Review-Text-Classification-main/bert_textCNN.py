import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.cuda.amp import autocast
from transformers import RobertaModel

# 配置参数
data_path = './dataset/'
save_path = './model/'
NUM_FILTERS = 128  # 减少卷积核数量
EMBEDDING_DIM = 768
DROPOUT = 0.1
NUM_CLASSES = 3
FILTER_SIZES = [2, 3]  # 减少卷积核尺寸
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class RobertaTextCNN(nn.Module):
    def __init__(self, roberta_path=None):
        super(RobertaTextCNN, self).__init__()

        # 加载RoBERTa模型
        self.roberta = RobertaModel.from_pretrained(roberta_path if roberta_path else 'roberta-base')
        self.roberta.to(device)

        # 冻结RoBERTa的前9层（只微调最后3层）
        for layer in self.roberta.encoder.layer[:-3]:
            for param in layer.parameters():
                param.requires_grad = False

        # 文本CNN部分
        self.convs = nn.ModuleList([
            nn.Conv2d(1, NUM_FILTERS, (fs, EMBEDDING_DIM))
            for fs in FILTER_SIZES
        ])
        self.dropout = nn.Dropout(DROPOUT)
        self.classifier = nn.Linear(NUM_FILTERS * len(FILTER_SIZES), NUM_CLASSES)

        # 初始化CNN权重
        for conv in self.convs:
            nn.init.kaiming_normal_(conv.weight)
        nn.init.kaiming_normal_(self.classifier.weight)

    def conv_and_pool(self, conv, x):
        """卷积+ReLU+最大池化"""
        x = F.relu(conv(x))  # [batch, num_filters, seq_len-filter_size+1, 1]
        x = F.max_pool2d(x, (x.size(2), x.size(3)))  # [batch, num_filters, 1, 1]
        return x.squeeze(3).squeeze(2)  # [batch, num_filters]

    def forward(self, input_ids, attention_mask=None):
        """前向传播（带梯度检查点和混合精度）"""
        # RoBERTa输出
        with autocast():
            roberta_outputs = checkpoint(
                self.roberta,
                input_ids,
                attention_mask=attention_mask,
                output_hidden_states=False
            )
            sequence_output = roberta_outputs.last_hidden_state  # [batch, seq_len, hidden_size]

            # 添加通道维度
            x = sequence_output.unsqueeze(1)  # [batch, 1, seq_len, hidden_size]

            # 并行卷积池化
            x = torch.cat([self.conv_and_pool(conv, x) for conv in self.convs], dim=1)
            x = self.dropout(x)
            logits = self.classifier(x)

        return logits, []  # 保持与原代码兼容的输出格式


# 示例用法
if __name__ == "__main__":
    # 初始化模型（可指定本地RoBERTa路径）
    model = RobertaTextCNN(roberta_path=save_path + 'roberta_model_train2.pth').to(device)

    # 打印参数量信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,} (占比{trainable_params / total_params:.1%})")

    # 测试输入（RoBERTa的输入格式）
    dummy_input = torch.randint(0, 50265, (8, 128)).to(device)  # batch_size=8, seq_len=128
    dummy_mask = torch.ones_like(dummy_input).to(device)

    # 前向传播测试
    with torch.no_grad():
        outputs, _ = model(dummy_input, dummy_mask)
        print(f"输出形状: {outputs.shape}")  # 应为[8, 3]