#BiLSTM-CRF
from utils import *
from model import *
from config import *
import torch
from torch.utils import data

if __name__ == '__main__':
    dataset = Dataset('test')
    loader = data.DataLoader(dataset, batch_size=16, collate_fn=collate_fn)

    with torch.no_grad():
        # 加载模型并移动到指定设备
        model = torch.load(MODEL_DIR + 'model_20.pth', map_location=DEVICE)
        model.to(DEVICE)
        model.eval()

        y_true_list = []
        y_pred_list = []

        id2label, _ = get_label()

        for b, (input, target, mask) in enumerate(loader):
            # ✅ 把 input, target, mask 都转到 DEVICE
            input = input.to(DEVICE)
            target = target.to(DEVICE)
            mask = mask.to(DEVICE)

            # 模型推理和损失计算
            y_pred = model(input, mask)
            loss = model.loss_fn(input, target, mask)

            print('>> batch:', b, 'loss:', loss.item())

            # 拼接返回值
            for lst in y_pred:
                y_pred_list.append([id2label[i] for i in lst])
            for y, m in zip(target, mask):
                y_true_list.append([id2label[i] for i in y[m == True].tolist()])

        # 输出分类报告
        print(report(y_true_list, y_pred_list))



        # # 整体准确率
        # y_true_tensor = torch.tensor(y_true_list)
        # y_pred_tensor = torch.tensor(y_pred_list)
        # accuracy = (y_true_tensor == y_pred_tensor).sum()/len(y_true_tensor)
        # print('>> total:', len(y_true_tensor), 'accuracy:', accuracy.item())
