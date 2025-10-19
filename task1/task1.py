import torch
import numpy as np
from sklearn.datasets import make_moons
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)
#生成数据集
def train_visualize(noise,lr,num_epochs=100,hidden_size=64):
    X,y=make_moons(n_samples=500,noise=noise,random_state=42)
    X=torch.tensor(X,dtype=torch.float32)
    y=torch.tensor(y,dtype=torch.long)

    '''
    # 数据可视化
    plt.figure(figsize=(8, 6))
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', edgecolors='black', s=30)
    plt.title("Make Moons Dataset")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.show()
    '''
    #参数初始化
    input_size=2
    output_size=2
    w1=torch.randn(input_size,hidden_size,requires_grad=True)*0.01
    b1=torch.zeros(hidden_size,requires_grad=True)
    w2=torch.randn(hidden_size,output_size,requires_grad=True)*0.01
    b2=torch.zeros(output_size,requires_grad=True)

    #training
    
    train_losses=[]
    for epoch in range(num_epochs):
        z1=X@w1+b1
        a1=torch.relu(z1)
        z2=a1@w2+b2
        log_probs=torch.log_softmax(z2,dim=1)
        loss=-log_probs.gather(1,y.unsqueeze(1)).squeeze().mean()
        train_losses.append(loss.item())

        probs=torch.softmax(z2,dim=1)  #归一化
        one_hot=torch.zeros_like(probs)
        one_hot[range(len(y)),y]=1
        dz2 = probs - one_hot  ############################################
        dw2=a1.t() @ dz2
        db2=dz2.sum(dim=0)
        da1=dz2@w2.t()
        dz1=da1*(z1>0)
        dw1=X.t()@dz1
        db1=dz1.sum(dim=0)
        w1=w1-lr*dw1
        b1=b1-lr*db1
        w2=w2-lr*dw2
        b2=b2-lr*db2

    #热力图数据################################################
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5   #画的区域比数据大一点，图好看
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                         np.linspace(y_min, y_max, 100))
    grid = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype=torch.float32)  #.ravel() 把 2-D 拉成 1-D（长度 10 000）;np.c_[...] 把两列向量拼成 (10000, 2) 的数组，每一行就是一个坐标点
    with torch.no_grad():
        z1 = grid @ w1 + b1
        a1 = torch.relu(z1)
        z2 = a1 @ w2 + b2
        probs = torch.softmax(z2, dim=1)  #每行 [P(类0), P(类1)]，且两行和为 1
        class_0_prob = probs[:, 0].reshape(xx.shape)
    return X, y, train_losses, xx, yy, class_0_prob

experiments=[
    {'noise':0.05,'lr':0.001},
    {'noise':0.05,'lr':0.01},
    {'noise':0.05,'lr':0.1},
    {'noise':0.2,'lr':0.001},
    {'noise':0.2,'lr':0.01},
    {'noise':0.2,'lr':0.1},
]
results={}
plt.figure(figsize=(15, 12))
for i,exp in enumerate(experiments):
    noise=exp['noise']
    lr=exp['lr']
    X,y,train_losses, xx, yy, class_0_prob=train_visualize(noise,lr)
    results[(noise,lr)]={
        'final_loss':train_losses[-1],
        'min_loss':min(train_losses),
        'X': X, 'y': y,
        'losses': train_losses,
        'xx': xx, 'yy': yy, 'class_0_prob': class_0_prob
    }
    
    plt.subplot(3, 2, i+1)  #i+1 表示第 i 张图
    plt.contourf(xx, yy, class_0_prob, levels=20, cmap='Blues', alpha=0.7)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', edgecolors='black', s=20)
    plt.title(f"Noise={noise}, LR={lr}\nFinal Loss: {train_losses[-1]:.4f}")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.axis('equal')
plt.tight_layout()
plt.show()

#折线图
plt.figure(figsize=(15,8))
for i,(key,res) in enumerate(results.items()):
    noise,lr=key
    train_losses=res['losses']
    plt.subplot(2,3,i+1)
    plt.plot(train_losses,label=f'Loss',color='blue')
    plt.title(f"Noise={noise}, LR={lr}")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.grid(True,alpha=0.3)
    plt.legend()
plt.tight_layout()
plt.show()