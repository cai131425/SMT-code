#LSTM+crf
from utils import *
from model2 import Model  # 导入你实际的模型类
from config import *

if __name__ == '__main__':
    dataset = Dataset('test')
    loader = data.DataLoader(dataset, batch_size=16, collate_fn=collate_fn)

    with torch.no_grad():
        # 创建模型实例
        model = Model()  # 创建模型实例，替换成你实际的模型类

        # 加载模型的state_dict
        model.load_state_dict(torch.load(MODEL_DIR2 + 'model_20.pth', map_location=DEVICE))

        y_true_list = []
        y_pred_list = []

        id2label, _ = get_label()

        for b, (input, target, mask) in enumerate(loader):
            y_pred = model(input, mask)  # 使用模型进行预测
            loss = model.loss_fn(input, target, mask)  # 计算损失

            print('>> batch:', b, 'loss:', loss.item())

            for lst in y_pred:
                y_pred_list.append([id2label[i] for i in lst])
            for y, m in zip(target, mask):
                y_true_list.append([id2label[i] for i in y[m == True].tolist()])

        print(report(y_true_list, y_pred_list))




