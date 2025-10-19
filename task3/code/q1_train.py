import torch
import matplotlib.pyplot as plt
torch.manual_seed(123)

from data import create_dataloaders
from model import CNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#===== 数据加载 =====
train_loader, val_loader = create_dataloaders()   

if __name__ == "__main__":
    #模型初始化
    model = CNN()
    model.to(device)

    # TODO: 设置你的 training parameters
    num_epochs = 50
    lr = 0.001
    weight_decay = 1e-4  #权重衰减——L2正则化；额外加上一个惩罚项。这个惩罚项与模型所有权重（weights）的平方和成正比

    # TODO: 设置你的 cross-entropy loss function
    loss_fn = torch.nn.CrossEntropyLoss()

    # TODO: 设置你的优化器，注意用上你的 lr 和 weight_decay
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
        weight_decay=1e-4
    )

    # TODO: 设置你的 learning rate scheduler
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer=optimizer,
        step_size=20,  #每20个epoch更新一次lr
        gamma=0.5      # 学习率乘以0.5
    )

    # 用于画图
    train_loss_list = []
    train_accuracy_list = []
    val_loss_list = []
    val_accuracy_list = []
    epoch_list = []

    #model=torch.compile(model)  本来想优化加速来着，结果没安装triton……

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for i, (images, labels) in enumerate(train_loader):  #enumerate() 计数器;i代表批次
            # TODO: 将图像和标签移动到设备上
            images=images.to(device,non_blocking=True)
            labels=labels.to(device,non_blocking=True)
            # TODO: 将梯度清零
            optimizer.zero_grad()
            # TODO: 通过模型进行前向传播
            outputs=model(images)
            # TODO: 计算损失
            loss = loss_fn(outputs,labels)   # 使用交叉熵损失计算预测与真实标签的差异

            # TODO: 反向传播，计算梯度
            loss.backward()
            # TODO: 更新权重
            optimizer.step()
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

        # 计算训练集每个 Epoch 的损失和准确率
        epoch_train_loss = running_loss / total
        epoch_train_acc = correct / total
        #保存epoch指标
        train_loss_list.append(epoch_train_loss)
        train_accuracy_list.append(epoch_train_acc)
        print(f"Epoch [{epoch+1}/{num_epochs}],Train Loss: {epoch_train_loss:.4f}, Train Acc: {epoch_train_acc:.4f}")

        #检查学习率更新
        current_lr=optimizer.param_groups[0]['lr']
        print(f"Learning Rate: {current_lr:.6f}")
        # 更新学习率：这里每个 epoch 调用一次 step，如果使用 per-batch 调度器，需要放到训练循环内部每个 batch 后
        scheduler.step()

        epoch_list.append(epoch)
        model.eval()
        with torch.no_grad():
            # Compute validation loss and accuracy
            correct, total = 0, 0
            epoch_val_loss = 0.
            for images, labels in val_loader:
                # TODO: 向前传播
                outputs = model(images.to(device))
                loss = loss_fn(outputs,labels.to(device))

                # TODO: 从模型输出中获取预测标签 label
                _,predicted = torch.max(outputs,1)

                # TODO: 累加 correct 和 total
                correct+=(predicted==labels.to(device)).sum().item()
                total+=labels.size(0)

            #计算验证指标
            epoch_val_accuracy = correct / total
            epoch_val_loss /= total
            val_loss_list.append(epoch_val_loss)
            val_accuracy_list.append(epoch_val_accuracy)


        print(f"Epoch [{epoch + 1}/{num_epochs}], Val Loss: {epoch_val_loss:.4f}, Val Acc: {epoch_val_accuracy:.4f}")

        # TODO: （可选）在这里，你可以保存效果最好的模型
        best = (epoch == 0) or (epoch_val_accuracy > max(val_accuracy_list))
        
        if best:
            best_val_acc = epoch_val_accuracy
            # 保存完整检查点（包含模型、优化器状态等）
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),  # 模型参数
                'optimizer_state_dict': optimizer.state_dict(),  # 优化器状态
                'val_accuracy': epoch_val_accuracy,  # 验证准确率
                'val_loss': epoch_val_loss,  # 验证损失
                'train_accuracy': epoch_train_acc,  # 训练准确率
                'train_loss': epoch_train_loss,  # 训练损失
            }, "best_model.pt")


    # 如果你之前没有保存模型，这里会保存最后一轮的模型状态
    #torch.save(model.state_dict(), "q1_model.pt")

    # 绘制 training 和 validation 的 loss 和 accuracy 曲线
    fig, axs = plt.subplots(2, 1, figsize=(10, 10))
    axs[0].plot(epoch_list, train_loss_list, label="Train")
    axs[0].plot(epoch_list, val_loss_list, label="Val")
    axs[0].set_yscale("log")

    axs[1].plot(epoch_list, train_accuracy_list, label="Train")
    axs[1].plot(epoch_list, val_accuracy_list, label="Val")

    axs[0].set_title("Loss")
    axs[1].set_title("Accuracy")

    for ax in axs:
        ax.legend()
        ax.grid()
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Value")

    plt.tight_layout()
    plt.savefig(f"q1_plots.png", dpi=300)
    plt.clf()
    plt.close()




