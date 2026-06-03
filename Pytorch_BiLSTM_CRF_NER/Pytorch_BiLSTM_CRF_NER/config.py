ORIGIN_DIR = './input/data1/' # 原始数据存储目录
ANNOTATION_DIR = './output/annotation2/' # 注释文件存储目录

TRAIN_SAMPLE_PATH = './output/train_sample2.txt' # 训练样本文件路径
TEST_SAMPLE_PATH = './output/test_sample2.txt' # 测试样本文件路径

VOCAB_PATH = './output/vocab3.txt' # 词汇表文件路径
LABEL_PATH = './output/label3.txt' # 标签文件路径

WORD_PAD = '<PAD>' # 用于填充的特殊词汇符号
WORD_UNK = '<UNK>' # 未知词汇符号

WORD_PAD_ID = 0 # 填充符号的ID
WORD_UNK_ID = 1 # 未知词汇符号的ID
LABEL_O_ID = 0 # 标签'O'（可能代表无特定标签）的ID

VOCAB_SIZE = 1651 # 词汇表的大小
EMBEDDING_DIM = 100 # 词嵌入向量的维度
HIDDEN_SIZE = 256 # 隐藏层的大小
TARGET_SIZE = 5 # 目标标签的数量
LR = 1e-4 # 学习率（用于优化器）
EPOCH = 100 # 训练的迭代次数

MODEL_DIR = './output/model/' # 训练后模型保存的目录
MODEL_DIR2 = './output/model2/'
MODEL_DIR3 = './output/model3/'

import torch # 导入 PyTorch 库

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'  # 检测是否有GPU可用，若有则使用'cuda'，否则使用'cpu'