# #LSTM+crf
# import torch
# import json
# import matplotlib.pyplot as plt
# from utils import *
# from model2 import *
# from config import *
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
#             target = target.to(DEVICE)
#             # 这里没有使用 mask，因为 forward 方法不需要 mask
#             y_pred = model(input)  # 只传递 input
#             loss = model.loss_fn(input, target)  # 只传递 input 和 target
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
#         # 保存模型，命名为 'model_epoch_{epoch_number}.pth'
#         model_path = f"{MODEL_DIR2}model_{e}.pth"
#         torch.save(model, model_path)
#
#     # 保存平均损失到 JSON 文件
#     with open('epoch_losses22.json', 'w') as f:
#         json.dump(epoch_losses, f)
#     print("Epoch losses saved to 'epoch_losses222.json'")
#
#     # 绘制损失折线图
#     plt.plot(range(EPOCH), epoch_losses, marker='o', linestyle='-', color='b', label='Loss')
#     plt.title('Training Loss Curve')
#     plt.xlabel('Epoch')
#     plt.ylabel('Average Loss')
#     plt.legend()
#     plt.grid(True)
#     plt.show()



import torch
import json
import matplotlib.pyplot as plt
from utils import *
from model2 import *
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
            target = target.to(DEVICE)
            mask = mask.to(DEVICE)  # 确保 mask 也传递到设备

            # 正确调用 forward 方法，传递 input 和 mask
            y_pred = model(input, mask)
            loss = model.loss_fn(input, target, mask)  # 传递 input, target, mask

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

        # 保存模型，命名为 'model_epoch_{epoch_number}.pth'
        model_path = f"{MODEL_DIR2}model_{e}.pth"
        torch.save(model.state_dict(), model_path)  # 仅保存模型参数

    # 保存平均损失到 JSON 文件
    with open('epoch_losses.json', 'w') as f:
        json.dump(epoch_losses, f)
    print("Epoch losses saved to 'epoch_losses22.json'")

    # 绘制损失折线图
    plt.plot(range(EPOCH), epoch_losses, marker='o', linestyle='-', color='b', label='Loss')
    plt.title('Training Loss Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Average Loss')
    plt.legend()
    plt.grid(True)
    plt.show()


