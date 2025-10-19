import torch
import torch.nn as nn
import torch.nn.functional as F


torch.manual_seed(123)

class CNN(nn.Module):
    def __init__(self,num_classes=10,input_height=32,input_width=32):   #num_classes: 分类数量，默认为10   input_height: 输入图像高度
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(  #数据需要满足特征图尺寸不变；输出尺寸 = (输入尺寸 - 卷积核大小 + 2×填充) / 步长 + 1
            in_channels=3,
            out_channels=16,
            kernel_size=7,
            stride=1,
            padding=3
        ) # Conv 1 layer
        self.bn1 = nn.BatchNorm2d(16) # BatchNorm layer
        self.relu1 = nn.ReLU()
        self.dropout1=nn.Dropout(p=0.2)
        self.conv2 = nn.Conv2d(
            in_channels=16,
            out_channels=32,
            kernel_size=3,
            padding=1,
            stride=1
        ) # Conv 2 layer
        self.bn2 = nn.BatchNorm2d(32) # BatchNorm layer
        self.relu2=nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout2=nn.Dropout(p=0.2)
        self.conv3 = nn.Conv2d(32,48,kernel_size=3,padding=1) # Conv 3 layer
        self.bn3 = nn.BatchNorm2d(48) # BatchNorm layer
        self.relu3=nn.ReLU()
        self.pool3=nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout3=nn.Dropout(p=0.2)
        self.conv4 = nn.Conv2d(48,64,kernel_size=3,padding=1) # Conv 4 layer
        self.bn4 = nn.BatchNorm2d(64) # BatchNorm layer
        self.relu4=nn.ReLU()
        self.pool4=nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout4=nn.Dropout(p=0.2)
        self.conv5 = nn.Conv2d(64,80,kernel_size=3,padding=1) # Conv 5 layer
        self.bn5 = nn.BatchNorm2d(80)
        self.relu5=nn.ReLU()
        self.dropout5=nn.Dropout(p=0.2)
        self.adaptive_pool = nn.AdaptiveAvgPool2d(1) # Avgpool layer
        self.fc = nn.Linear(80,num_classes) # Linear layer

        self.input_height=input_height
        self.input_width=input_width
    
    def forward(self, x, intermediate_outputs=False):
        # TODO: 按照题目描述中的示意图计算前向传播的输出，如果 intermediate_outputs 为 True，也返回各个卷积层的输出。
        x=self.conv1(x)
        x=self.bn1(x)
        x=self.relu1(x)
        x=self.dropout1(x)
        if intermediate_outputs:
            conv1_out=x.clone()

        x=self.conv2(x)
        x=self.bn2(x)
        x=self.relu2(x)
        x=self.pool2(x)
        x=self.dropout2(x)
        if intermediate_outputs:
            conv2_out=x.clone()

        x=self.conv3(x)
        x=self.bn3(x)
        x=self.relu3(x)
        x=self.pool3(x)
        x=self.dropout3(x)
        if intermediate_outputs:
            conv3_out=x.clone()

        x=self.conv4(x)
        x=self.bn4(x)
        x=self.relu4(x)
        x=self.pool4(x)
        x=self.dropout4(x)
        if intermediate_outputs:
            conv4_out=x.clone()

        x=self.conv5(x)
        x=self.bn5(x)
        x=self.relu5(x)
        x=self.dropout5(x)
        if intermediate_outputs:
            conv5_out=x.clone()

        x=self.adaptive_pool(x)
        x=x.view(x.size(0),-1)  #view() 函数将原始张量重塑为一个新的张量，而不改变数据的内容。 -1 表示自动计算该维度的大小，以确保总元素数量保持不变
        final_out=self.fc(x)

        if intermediate_outputs:
            return final_out, [conv1_out, conv2_out, conv3_out, conv4_out, conv5_out]
        else:
            return final_out

