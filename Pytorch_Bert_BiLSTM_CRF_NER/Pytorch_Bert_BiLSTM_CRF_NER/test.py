from utils import *
from model import *
from config import *
from TorchCRF import CRF

if __name__ == '__main__':
    dataset = Dataset('test')
    loader = data.DataLoader(dataset, batch_size=16, collate_fn=collate_fn)

    with torch.no_grad():
        # 加载模型并确保模型在指定的设备上
        model = torch.load(MODEL_DIR + 'model_20.pth', map_location=DEVICE)
        model = model.to(DEVICE)  # 确保模型在正确的设备上

        y_true_list = []
        y_pred_list = []

        id2label, _ = get_label()

        # 遍历数据集
        for b, (input, target, mask) in enumerate(loader):
            # 将输入、目标、掩码张量移到与模型相同的设备上
            input, target, mask = input.to(DEVICE), target.to(DEVICE), mask.to(DEVICE)

            # 模型预测
            y_pred = model(input, mask)
            loss = model.loss_fn(input, target, mask)

            # 输出当前批次的损失
            print('>> batch:', b, 'loss:', loss.item())

            # 收集预测结果
            for lst in y_pred:
                y_pred_list.append([id2label[i] for i in lst])

            # 收集真实标签
            for y, m in zip(target, mask):
                y_true_list.append([id2label[i] for i in y[m == True].tolist()])

        # 输出分类报告
        print(report(y_true_list, y_pred_list))



        # # 整体准确率
        # y_true_tensor = torch.tensor(y_true_list)
        # y_pred_tensor = torch.tensor(y_pred_list)
        # accuracy = (y_true_tensor == y_pred_tensor).sum()/len(y_true_tensor)
        # print('>> total:', len(y_true_tensor), 'accuracy:', accuracy.item())
        