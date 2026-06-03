ORIGIN_DIR = './input/origin/' # 原始数据存储目录
ANNOTATION_DIR = './output/annotation/' # 注释文件存储目录

TRAIN_SAMPLE_PATH = './output/train_sample.txt' # 训练样本文件路径
TEST_SAMPLE_PATH = './output/test_sample.txt' # 测试样本文件路径

VOCAB_PATH = './output/vocab.txt' # 词汇表文件路径
LABEL_PATH = './output/label.txt' # 标签文件路径

WORD_PAD = '<PAD>' # 用于填充的特殊词汇符号
WORD_UNK = '<UNK>' # 未知词汇符号

WORD_PAD_ID = 0 # 填充符号的ID
WORD_UNK_ID = 1 # 未知词汇符号的ID
LABEL_O_ID = 0 # 标签'O'（可能代表无特定标签）的ID

VOCAB_SIZE = 514 # 词汇表的大小
# EMBEDDING_DIM = 2 # 词嵌入向量的维度
HIDDEN_SIZE = 256 # 隐藏层的大小
TARGET_SIZE = 9 # 目标标签的数量
LR = 1e-4 # 学习率（用于优化器）
EPOCH = 21 # 训练的迭代次数

MODEL_DIR = './output/model/' # 训练后模型保存的目录

import torch # 导入 PyTorch 库

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'  # 检测是否有GPU可用，若有则使用'cuda'，否则使用'cpu'

# bert改造
BERT_MODEL = 'D:/python/python-download/pythonProject1/HuggingFace_demo/huggingface/bert-base-chinese'
EMBEDDING_DIM = 768
MAX_POSITION_EMBEDDINGS = 512