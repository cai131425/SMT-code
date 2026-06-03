from glob import glob
import os
import random
import pandas as pd
from config import *  # 引入配置文件中的参数

# 解析标注文件，返回字典 {索引: 标签}
def get_annotation(ann_path):
    anns = {}
    try:
        with open(ann_path, 'r', encoding='utf-8') as file:
            for line in file.readlines():
                parts = line.split('\t')
                if len(parts) < 2:
                    continue
                arr = parts[1].split()
                if len(arr) < 3:
                    continue
                name = arr[0]
                try:
                    start = int(arr[1])
                    end = int(arr[-1])
                except ValueError:
                    print(f"警告：文件 {ann_path} 解析错误，跳过该行：{arr}")
                    continue

                if end - start > 50:  # 忽略超长标注
                    continue

                if start < 0 or end < 0:
                    print(f"警告：文件 {ann_path} 发现负索引：start={start}, end={end}")
                    continue

                anns[start] = 'B-' + name
                for i in range(start + 1, end):
                    anns[i] = 'I-' + name
    except Exception as e:
        print(f"错误：读取文件 {ann_path} 失败：{e}")
    return anns


# 读取文本文件，去除换行符，保证索引匹配
def get_text(txt_path):
    try:
        with open(txt_path, 'r', encoding='utf-8') as file:
            text = file.read()
            return text.replace('\n', ' ')  # 保持索引一致
    except Exception as e:
        print(f"错误：读取文本 {txt_path} 失败：{e}")
        return ""


# 建立文字和标签对应关系
def generate_annotation():
    for txt_path in glob(ORIGIN_DIR + '*.txt'):
        ann_path = txt_path[:-3] + 'ann'
        if not os.path.exists(ann_path):
            print(f"警告：未找到 {ann_path}，跳过 {txt_path}")
            continue

        anns = get_annotation(ann_path)
        text = get_text(txt_path)

        if not text:  # 防止空文本报错
            print(f"警告：文件 {txt_path} 为空，跳过")
            continue

        # 创建 DataFrame
        df = pd.DataFrame({'word': list(text), 'label': ['O'] * len(text)})

        # 过滤无效索引
        valid_keys = [k for k in anns.keys() if k < len(df)]
        if len(valid_keys) < len(anns):
            print(f"警告：{txt_path} 存在超出文本长度的索引 {set(anns.keys()) - set(valid_keys)}")

        df.loc[valid_keys, 'label'] = [anns[k] for k in valid_keys]

        # 导出文件
        file_name = os.path.split(txt_path)[1]
        df.to_csv(ANNOTATION_DIR + file_name, header=None, index=None)
        print(f"已处理：{txt_path}")


# 拆分训练集和测试集
def split_sample(test_size=0.3):
    files = glob(ANNOTATION_DIR + '*.txt')
    if not files:
        print("错误：没有找到标注文件，无法拆分训练/测试集")
        return

    random.seed(0)
    random.shuffle(files)
    n = int(len(files) * test_size)
    test_files = files[:n]
    train_files = files[n:]

    merge_file(train_files, TRAIN_SAMPLE_PATH)
    merge_file(test_files, TEST_SAMPLE_PATH)


def merge_file(files, target_path):
    with open(target_path, 'w', encoding='utf-8') as file:  # 'w' 避免重复追加
        for f in files:
            text = open(f, encoding='utf-8').read()
            file.write(text)
    print(f"已合并 {len(files)} 个文件到 {target_path}")


# 生成词表
def generate_vocab():
    try:
        df = pd.read_csv(TRAIN_SAMPLE_PATH, usecols=[0], names=['word'])
        vocab_list = [WORD_PAD, WORD_UNK] + df['word'].value_counts().keys().tolist()
        vocab_list = vocab_list[:VOCAB_SIZE]
        vocab_dict = {v: k for k, v in enumerate(vocab_list)}
        vocab = pd.DataFrame(list(vocab_dict.items()))
        vocab.to_csv(VOCAB_PATH, header=None, index=None)
        print(f"已生成词表 {VOCAB_PATH}")
    except Exception as e:
        print(f"错误：生成词表失败：{e}")


# 生成标签表
def generate_label():
    try:
        df = pd.read_csv(TRAIN_SAMPLE_PATH, usecols=[1], names=['label'])
        label_list = df['label'].value_counts().keys().tolist()
        label_dict = {v: k for k, v in enumerate(label_list)}
        label = pd.DataFrame(list(label_dict.items()))
        label.to_csv(LABEL_PATH, header=None, index=None)
        print(f"已生成标签表 {LABEL_PATH}")
    except Exception as e:
        print(f"错误：生成标签表失败：{e}")


if __name__ == '__main__':
    print("开始数据处理...")

    # 生成标注数据
    generate_annotation()

    # 拆分训练/测试集
    split_sample()

    # 生成词表
    generate_vocab()

    # 生成标签表
    generate_label()

    print("数据处理完成！")


