import torch
from torch.utils import data
from config import *
import pandas as pd
from seqeval.metrics import classification_report

from transformers import BertTokenizer
from transformers import logging

logging.set_verbosity_warning()

# 该代码框架可用于**命名实体识别（NER）**任务，例如在文本中识别出人名、地名、机构名等实体。
# 它能够将原始标注数据（单词与标签）转换为模型可以处理的格式，并提供训练数据和评估模型性能的手段。
# 这段代码的主要目的是加载数据集，创建数据加载器 (DataLoader)，并打印出数据加载器中的一个批次的数据。
def get_vocab():
    #  读取包含词汇及其对应ID的CSV文件。文件路径由 VOCAB_PATH 指定，列名分别为 'word' 和 'id'
    df = pd.read_csv(VOCAB_PATH, names=['word', 'id'])
    return list(df['word']), dict(df.values)


def get_label():
    df = pd.read_csv(LABEL_PATH, names=['label', 'id'])
    return list(df['label']), dict(df.values)


class Dataset(data.Dataset):

    def __init__(self, type='train', base_len=50):
        super().__init__()
        self.base_len = base_len        # 每个数据片段的长度
        # 根据传入的类型选择数据文件路径，训练集或测试集
        sample_path = TRAIN_SAMPLE_PATH if type == 'train' else TEST_SAMPLE_PATH
        # 读取 CSV 文件，加载数据，列名为 'word' 和 'label'
        self.df = pd.read_csv(sample_path, names=['word', 'label'])
        # 返回：词汇列表，词汇与其对应 ID 的字典
        _, self.word2id = get_vocab()
        _, self.label2id = get_label()
        self.get_points()               # 调用 get_points 方法，生成数据片段的索引列表
        print('1')
        # 初始化Bert
        self.tokenizer = BertTokenizer.from_pretrained(BERT_MODEL)

    # 计算分割点
    def get_points(self):
        self.points = [0]
        i = 0
        while True:
            # 如果游标超过了数据长度，则记录终点并结束循环
            if i + self.base_len >= len(self.df):
                self.points.append(len(self.df))
                break
            # 如果游标处于片段末尾，且标签为 'O'（通常表示非实体），则记录分段点
            if self.df.loc[i + self.base_len, 'label'] == 'O':
                i += self.base_len
                self.points.append(i)
            # 否则游标向前移动一位，继续检查
            else:
                i += 1

    def __len__(self):
        return len(self.points) - 1

    def __getitem__(self, index):
        df = self.df[self.points[index]:self.points[index + 1]]             # 获取当前索引对应的片段数据
        word_unk_id = self.word2id[WORD_UNK]                                # 获取“默认”的未知词汇和标签 ID
        label_o_id = self.label2id['O']
        # 遍历一个包含单词的 Pandas 列，并将每个单词转换为其在 word2id 字典中对应的 ID。如果某个单词在字典中找不到，就会使用一个默认的 ID（即 word_unk_id）来代替
        # input = [self.word2id.get(w, word_unk_id) for w in df['word']]
        # 注意:先自己将句子做分词，再转id，避免bert自动分词导致句子长度变化
        input = self.tokenizer.encode(list(df['word']), add_special_tokens=False)
        target = [self.label2id.get(l, label_o_id) for l in df['label']]    # 将标签转换为对应的 ID，如果不存在则使用标签 'O' 的 ID
        # return input, target
        # bert要求句子长度不能超过512
        return input[:MAX_POSITION_EMBEDDINGS], target[:MAX_POSITION_EMBEDDINGS]


def collate_fn(batch):
    batch.sort(key=lambda x: len(x[0]), reverse=True)
    max_len = len(batch[0][0])
    input = []
    target = []
    mask = []
    for item in batch:
        pad_len = max_len - len(item[0])
        input.append(item[0] + [WORD_PAD_ID] * pad_len)
        target.append(item[1] + [LABEL_O_ID] * pad_len)
        mask.append([1] * len(item[0]) + [0] * pad_len)
    return torch.tensor(input), torch.tensor(target), torch.tensor(mask).bool()


def extract(label, text):
    i = 0
    res = []
    while i < len(label):
        if label[i] != 'O':
            prefix, name = label[i].split('-')
            start = end = i
            i += 1
            while i < len(label) and label[i] == 'I-' + name:
                end = i
                i += 1
            res.append([name, text[start:end + 1]])
        else:
            i += 1
    return res


def report(y_true, y_pred):
    return classification_report(y_true, y_pred)
    

if __name__ == '__main__':
    dataset = Dataset()
    loader = data.DataLoader(dataset, batch_size=100, collate_fn=collate_fn)
    print(next(iter(loader)))


