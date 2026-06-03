from utils import *
from model import *
from config import *

import matplotlib.pyplot as plt
import json
import torch
from torch.utils import data

if __name__ == '__main__':
    dataset = Dataset()
    loader = data.DataLoader(
        dataset,
        batch_size=16,
        shuffle=True,
        collate_fn=collate_fn,
    )

    model = Model().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    epoch_losses = []  # ✅ 初始化用于记录每个 epoch 的平均损失

    for e in range(EPOCH):
        total_loss = 0.0
        batch_count = 0

        for b, (input, target, mask) in enumerate(loader):
            input = input.to(DEVICE)
            mask = mask.to(DEVICE)
            target = target.to(DEVICE)

            y_pred = model(input, mask)
            loss = model.loss_fn(input, target, mask)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            batch_count += 1

            print('>> epoch:', e, 'batch:', b, 'loss:', loss.item())

        avg_loss = total_loss / batch_count if batch_count > 0 else 0
        epoch_losses.append(avg_loss)  # ✅ 添加到列表中

        torch.save(model, MODEL_DIR + f'model_{e}.pth')

    # 保存平均损失到 JSON 文件
    with open('epoch_losses3.json', 'w') as f:
        json.dump(epoch_losses, f)
    print("Epoch losses saved to 'epoch_losses3.json'")

    # 绘制损失折线图
    plt.plot(range(EPOCH), epoch_losses, marker='o', linestyle='-', color='b', label='Loss')
    plt.title('Training Loss Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Average Loss')
    plt.legend()
    plt.grid(True)
    # plt.savefig('loss_curve.png')
    plt.show()

