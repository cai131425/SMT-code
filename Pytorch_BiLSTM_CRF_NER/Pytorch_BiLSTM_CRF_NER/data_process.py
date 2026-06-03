from glob import glob
import os
import random
import pandas as pd
from config import *


# 根据标注文件生成对应关系
# （这个函数从一个文件中读取标注信息，并将每个标注按开始和结束位置存储为字典格式。
# 标注的开始位置标记为 'B-名称'（表示开始），中间部分标记为 'I-名称'（表示内部）。如果标注长度超过 50 个字符，则会跳过不处理。）
def get_annotation(ann_path):
    anns = {}
    with open(ann_path, 'r', encoding='utf-8') as file:
        for line in file.readlines():
            parts = line.split('\t')
            if len(parts) < 2:  # 防止索引超出范围
                continue
            arr = parts[1].split()
            if len(arr) < 3:  # 确保有名称、开始、结束位置
                continue
            name = arr[0]
            start = int(arr[1])
            end = int(arr[-1])
            if end - start > 50:  # 跳过长度超过 50 的标注
                continue
            anns[start] = 'B-' + name
            for i in range(start + 1, end):
                anns[i] = 'I-' + name
    return anns

# def get_annotation(ann_path):
#     with open(ann_path, 'r', encoding='utf-8') as file:
#         anns = {}
#         for line in file.readlines():
#             arr = line.split('\t')[1].split()
#             name = arr[0]
#             start = int(arr[1])
#             end = int(arr[-1])
#             # 标注太长，可能有问题
#             if end - start > 50:
#                 continue
#             anns[start] = 'B-' + name
#             for i in range(start + 1, end):
#                 anns[i] = 'I-' + name
#         return anns


def get_text(txt_path):
    with open(txt_path,'r', encoding='utf-8') as file:
        return file.read()


# 建立文字和标签对应关系
# （该代码通过读取文本文件和对应的标注文件，建立文字和标注标签的对应关系。默认情况下，所有字符的标签为 'O'（表示无标注），
# 并根据标注文件更新部分字符的标签（如 'B-' 和 'I-' 标签）。处理完后，它将结果以CSV格式保存到指定目录 ANNOTATION_DIR 中。)
def generate_annotation():
    for txt_path in glob(ORIGIN_DIR + '*.txt'):
        ann_path = txt_path[:-3] + 'ann'
        anns = get_annotation(ann_path)
        text = get_text(txt_path)
        # 建立文字和标注对应
        df = pd.DataFrame({'word': list(text), 'label': ['O'] * len(text)})
        df.loc[anns.keys(), 'label'] = list(anns.values())
        # 导出文件
        file_name = os.path.split(txt_path)[1]
        df.to_csv(ANNOTATION_DIR + file_name, header=None, index=None)


# 拆分训练集和测试集
def split_sample(test_size=0.3):
    files = glob(ANNOTATION_DIR + '*.txt')
    random.seed(0)
    random.shuffle(files)
    n = int(len(files) * test_size)
    test_files = files[:n]
    train_files = files[n:]
    # 合并文件
    merge_file(train_files, TRAIN_SAMPLE_PATH)
    merge_file(test_files, TEST_SAMPLE_PATH)


def merge_file(files, target_path):
    with open(target_path, 'a',encoding='utf-8') as file:
        for f in files:
            text = open(f,encoding='utf-8').read()
            file.write(text)


# 生成词表
def generate_vocab():
    df = pd.read_csv(TRAIN_SAMPLE_PATH, usecols=[0], names=['word'])
    vocab_list = [WORD_PAD, WORD_UNK] + df['word'].value_counts().keys().tolist()
    vocab_list = vocab_list[:VOCAB_SIZE]
    vocab_dict = {v: k for k, v in enumerate(vocab_list)}
    vocab = pd.DataFrame(list(vocab_dict.items()))
    vocab.to_csv(VOCAB_PATH, header=None, index=None)


# 生成标签表
def generate_label():
    df = pd.read_csv(TRAIN_SAMPLE_PATH, usecols=[1], names=['label3'])
    label_list = df['label3'].value_counts().keys().tolist()
    label_dict = {v: k for k, v in enumerate(label_list)}
    label = pd.DataFrame(list(label_dict.items()))
    label.to_csv(LABEL_PATH, header=None, index=None)


if __name__ == '__main__':
    # 建立文字和标签对应关系
    generate_annotation()

    # 拆分训练集和测试集
    split_sample()

    # 生成词表
    generate_vocab()

    # 生成标签表
    generate_label()
