
import torch
from torch.utils.data import DataLoader    #当你在 DataLoader 中设置 num_workers > 0 时，PyTorch 会启动多个子进程来并行加载数据。但在 Windows 上，Python 的多进程机制和 Linux 不同，必须在 if __name__ == '__main__': 块中启动这些进程，否则会报这个错误。
from torchvision.datasets import ImageFolder
from torchvision import transforms

torch.manual_seed(123)


def create_dataloaders():    # TODO: 定义训练集的数据预处理与增强
    train_tf = transforms.Compose([  #便于组合多个变换
        transforms.Resize((224,224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],    # RGB三通道的均值
            std=[0.2470, 0.2435, 0.2616]
        )
    ])
    val_tf = transforms.Compose([
        transforms.Resize([224,224]),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616])
    ]) # TODO: 定义验证集的数据预处理

    train_dataset = ImageFolder(root='D:/code/JoTang/code_structure/custom_image_dataset/train',transform=train_tf) # TODO: 加载训练集，并确保应用训练集的 transform
    val_dataset = ImageFolder(root='D:/code/JoTang/code_structure/custom_image_dataset/val',transform=val_tf) # TODO: 加载验证集

    train_loader =DataLoader(dataset=train_dataset,batch_size=64,shuffle=True,num_workers=4,pin_memory=True) # TODO: 创建训练集 dataloader
    val_loader = DataLoader(dataset=val_dataset,batch_size=64,shuffle=False,num_workers=4,pin_memory=True) # TODO: 创建验证集 dataloader

    return train_loader, val_loader

