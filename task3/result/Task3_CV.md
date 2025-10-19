#### 代码实现思路

按照图片设计，结合查到的相应的函数等代码框架辅助完成：

1. 先导入数据集，对数据进行数据预处理和数据集划分，设置学习率、训练轮数等超参数
2. 后用__init__函数定义分类数和输入尺寸，初始化模型，然后定义forward函数实现前向传播，经过卷积层、批归一化、激活函数、池化层、dropout，循环多次后最后进入全连接层判断图片属于哪个类别
3. 定义损失函数交叉熵损失，优化器Adam，学习率调度器steplr调整学习速度
4. 最后检验模型，在没有标签的测试集上进行训练，得到预测的类别标签

#### 结果分析

经过50轮训练后，训练集准确率达到接近0.8，说明训练有效，学习能力正常，基础泛化能力存在，但是验证集准确率仅有0.6且波动较大，可能会出现了一定程度上的过拟合

可能需要学习率调度（采用余弦退火），强化数据增强`transforms.ColorJitter(brightness=0.2,contrast=0.2, saturation=0.2)`

激活函数ReLU可能太基础限制非线性表达能力

当前批次大小可能不适合数据分布,可调整批次大小

![q1_plots](q1_plots.png)



## 问题汇总

### CV训练问题

1. **位置问题**: 整个验证块（从 [model.eval()](vscode-file://vscode-app/c:/Program Files/Microsoft VS Code/resources/app/out/vs/code/electron-browser/workbench/workbench.html) 开始）被放在了 [for epoch in range(num_epochs):](vscode-file://vscode-app/c:/Program Files/Microsoft VS Code/resources/app/out/vs/code/electron-browser/workbench/workbench.html) 循环的**外面**。这意味着你的模型只会训练完所有 [num_epochs](vscode-file://vscode-app/c:/Program Files/Microsoft VS Code/resources/app/out/vs/code/electron-browser/workbench/workbench.html) 之后，才进行**一次**验证。通常，我们希望在**每个 epoch** 训练结束后都进行一次验证，以便监控模型性能并保存最佳模型。
2. **计算错误**: 在验证循环中，你计算了每个批次的 [loss](vscode-file://vscode-app/c:/Program Files/Microsoft VS Code/resources/app/out/vs/code/electron-browser/workbench/workbench.html)，但没有把它累加到 [epoch_val_loss](vscode-file://vscode-app/c:/Program Files/Microsoft VS Code/resources/app/out/vs/code/electron-browser/workbench/workbench.html) 中。[epoch_val_loss](vscode-file://vscode-app/c:/Program Files/Microsoft VS Code/resources/app/out/vs/code/electron-browser/workbench/workbench.html) 一直是 0，所以最后 [epoch_val_loss /= total](vscode-file://vscode-app/c:/Program Files/Microsoft VS Code/resources/app/out/vs/code/electron-browser/workbench/workbench.html) 的结果也总是 0。
3. **准确率震荡**：增加dropout，随即丢弃一些神经元防止过拟合
4. **池化层配置错误**：池化层没有设置stride，使用默认的stride=kernel_size,导致图像比例太小，注意用公式：输出尺寸 = (输入尺寸 - kernel_size + 2×padding) / stride + 1，才能有效下采样增加感受野
5. 前向传播forward中的函数如ReLU、dropout、linear等必须先在self中定义
6. Windows中使用多进程加速需要将包含多进程的部分放在if __name__ == "__main__":中
7. 保存的模型文件包含了整个训练状态，而不仅仅是模型参数，后续在只需加载模型参数时需要先加载到checkpoint之后才能model.load_state_dict