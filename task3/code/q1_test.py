import torch
import os

from PIL import Image
from glob import glob
from model import CNN
from torchvision import transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN()
model.to(device)
checkpoint = torch.load("best_model.pt", weights_only=False)  #加载的整个训练状态，而不仅仅是模型参数
model.load_state_dict(checkpoint['model_state_dict'])

model.eval()   #会关闭dropout和batch normalization的随机性

test_images = sorted(glob("D:/code/JoTang/code_structure/custom_image_dataset/test_unlabeled/*.png"))
#print(f"找到 {len(test_images)} 张测试图片")

# TODO: 创建测试时的图像 transformations.
test_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616])
])

test_write = open("q1_test.txt", "w")   # 打开文件准备写入预测结果
for imgfile in test_images:
    filename = os.path.basename(imgfile)
    img = Image.open(imgfile)
    img = test_tf(img)
    img = img.unsqueeze(0).to(device)

    # TODO: 使模型进行前向传播并获取预测标签，predicted 是一个 PyTorch 张量，包含预测的标签，值为 0 到 9 之间的单个整数（包含 0 和 9）
    with torch.no_grad():
        outputs = model(img)
        _,predicted = torch.max(outputs,1)  #outputs.argmax(dim=1)  #返回每行最大值的索引

    test_write.write(f"{filename},{predicted.item()}\n")
test_write.close()