#BERT-BiLSTM-CRF
# from utils import *
# from model3 import *
# from config import *
# import matplotlib.pyplot as plt
#
# if __name__ == '__main__':
#     dataset = Dataset()
#     loader = data.DataLoader(
#         dataset,
#         batch_size=100,
#         shuffle=True,
#         collate_fn=collate_fn,
#     )
#
#     model = Model().to(DEVICE)
#     optimizer = torch.optim.Adam(model.parameters(), lr=LR)
#
#     # 用于记录每个 epoch 的平均损失
#     epoch_losses = []
#
#     for e in range(EPOCH):
#         epoch_loss = 0  # 累积损失
#         batch_count = 0  # 批次计数
#
#         for b, (input, target, mask) in enumerate(loader):
#             input = input.to(DEVICE)
#             mask = mask.to(DEVICE)
#             target = target.to(DEVICE)
#
#             y_pred = model(input, mask)
#             loss = model.loss_fn(input, target, mask)
#
#             optimizer.zero_grad()
#             loss.backward()
#             optimizer.step()
#
#             # 累计损失
#             epoch_loss += loss.item()
#             batch_count += 1
#
#             if b % 10 == 0:
#                 print('>> epoch:', e, 'batch:', b, 'loss:', loss.item())
#
#         # 计算并记录该 epoch 的平均损失
#         avg_loss = epoch_loss / batch_count
#         epoch_losses.append(avg_loss)
#         print(f'>> End of epoch {e}, average loss: {avg_loss:.4f}')
#
#         # 覆盖保存模型，只保留最后一个
#         torch.save(model, MODEL_DIR3 + f'model_{e}.pth')
#
#     # 绘制损失折线图
#     plt.plot(range(EPOCH), epoch_losses, marker='o', linestyle='-', color='b', label='Loss')
#     plt.title('Training Loss Curve')
#     plt.xlabel('Epoch')
#     plt.ylabel('Average Loss')
#     plt.legend()
#     plt.grid(True)
#     # plt.savefig('loss_curve.png')  # 保存折线图为文件
#     plt.show()

import json
import torch
import matplotlib.pyplot as plt
from utils import *
from model3 import *
from config import *

if __name__ == '__main__':
    dataset = Dataset()
    loader = data.DataLoader(
        dataset,
        batch_size=100,
        shuffle=True,
        collate_fn=collate_fn,
    )

    model = Model().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # 用于记录每个 epoch 的平均损失
    epoch_losses = []

    for e in range(EPOCH):
        epoch_loss = 0  # 累积损失
        batch_count = 0  # 批次计数

        for b, (input, target, mask) in enumerate(loader):
            input = input.to(DEVICE)
            mask = mask.to(DEVICE)
            target = target.to(DEVICE)

            y_pred = model(input, mask)
            loss = model.loss_fn(input, target, mask)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 累计损失
            epoch_loss += loss.item()
            batch_count += 1

            if b % 10 == 0:
                print('>> epoch:', e, 'batch:', b, 'loss:', loss.item())

        # 计算并记录该 epoch 的平均损失
        avg_loss = epoch_loss / batch_count
        epoch_losses.append(avg_loss)
        print(f'>> End of epoch {e}, average loss: {avg_loss:.4f}')

        # 保存每个 epoch 的模型，只保留最后一个
        torch.save(model, MODEL_DIR3 + f'model_{e}.pth')

    # 保存损失数据到 JSON 文件
    with open('epoch_losses.json', 'w') as f:
        json.dump(epoch_losses, f)
    print("Epoch losses saved to 'epoch_losses222.json'")

    # 绘制损失折线图
    plt.plot(range(EPOCH), epoch_losses, marker='o', linestyle='-', color='b', label='Loss')
    plt.title('Training Loss Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Average Loss')
    plt.legend()
    plt.grid(True)
    plt.show()
