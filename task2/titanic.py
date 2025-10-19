import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
import time

#加载数据集
train_data=pd.read_csv('train.csv')
test_data=pd.read_csv('test.csv')

#数据预处理
all_data=pd.concat([train_data.drop('Survived',axis=1),test_data],ignore_index=True)
all_data['Age'].fillna(all_data['Age'].median(),inplace=True)
all_data['Fare'].fillna(all_data['Fare'].median(),inplace=True)
all_data['Embarked'].fillna(all_data['Embarked'].mode()[0],inplace=True)
all_data['Cabin'].fillna('Unknown', inplace=True) 

#特征工程    sex,embarked,cabin,title()
all_data['Sex']=all_data['Sex'].map({'male':1,'female':0})
embarked_dummies=pd.get_dummies(all_data['Embarked'],prefix='Embarked')

all_data['Cabin_Class']=all_data['Cabin'].str[0].fillna('U')
cabin_dummies=pd.get_dummies(all_data['Cabin_Class'],prefix='Cabin')
all_data=pd.concat([all_data,cabin_dummies],axis=1)

all_data['Title']=all_data['Name'].str.extract('( [A-Za-z]+)\.',expand=False)
common_titles = ['Mr', 'Mrs', 'Miss', 'Master']
all_data['Title']=all_data['Title'].apply(lambda x:x if x in common_titles else 'Rare')
title_dummies=pd.get_dummies(all_data['Title'],prefix='Title')
all_data=pd.concat([all_data,title_dummies],axis=1)
fetures_to_drop = ['PassengerId', 'Name', 'Ticket', 'Cabin', 'Embarked', 'Cabin_Class', 'Title']
all_data.drop(fetures_to_drop,axis=1,inplace=True)

#归一化
scaler=StandardScaler()
num_fetures=['Age', 'Fare']
all_data[num_fetures]=scaler.fit_transform(all_data[num_fetures])

#分离训练集和测试集
X_train=all_data.iloc[:len(train_data)].values
y_train=train_data['Survived'].values
X_test=all_data.iloc[len(test_data):].values

X_train_split,X_val,y_train_split, y_val=train_test_split(X_train,y_train,test_size=0.2,random_state=42)

#构建神经网络模型
class titanicnet(nn.Module):
    def __init__(self, input_size):
        super(titanicnet,self).__init__()
        self.fc1=nn.Linear(input_size,64)
        self.fc2=nn.Linear(64,32)
        self.fc3 = nn.Linear(32, 1)
        self.relu=nn.ReLU()
        self.sigmoid=nn.Sigmoid()
    def forward(self,x):
        x=self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x=self.sigmoid(self.fc3(x))
        return x
    
input_size=X_train_split.shape[1]
model=titanicnet(input_size)
#损失函数和优化器
criterion=nn.BCELoss()
optimizer=optim.Adam(model.parameters(), lr=0.001)

#训练模型
X_train_split=X_train_split.astype(np.float32)
y_train_split=y_train_split.astype(np.float32).reshape(-1,1)  #.reshape(-1, 1) 的作用就是将一维的标签数组 [0, 1, 1, 0, ...] (形状 (n,)) 转换成一个二维的列向量 [[0], [1], [1], [0], ...] (形状 (n, 1))
X_val=X_val.astype(np.float32)                                #保证预测输出和真实标签形状一样
y_val=y_val.astype(np.float32).reshape(-1,1)
X_train_tensor=torch.tensor(X_train_split,dtype=torch.float32)
y_train_tensor=torch.tensor(y_train_split,dtype=torch.float32)
X_val_tensor=torch.tensor(X_val,dtype=torch.float32)
y_val_tensor=torch.tensor(y_val,dtype=torch.float32)

num_epochs=1000
best_val_acc = 0
patience = 50  # 早停耐心值
no_improve = 0

for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()
    outputs=model(X_train_tensor)
    loss=criterion(outputs,y_train_tensor)
    loss.backward()
    optimizer.step()

    model.eval()
    with torch.no_grad():
        val_outputs=model(X_val_tensor)
        val_preds=(val_outputs>=0.5).float().numpy().flatten()  #将概率转换为二分类预测结果
        val_acc=accuracy_score(y_val,val_preds)
    if val_acc>best_val_acc:   #早停机制
        best_val_acc=val_acc
        no_improve=0
        
    else:
        no_improve+=1
        if no_improve>=patience:
            print(f"Early stopping at epoch {epoch+1}")
            break
    if epoch % 100 == 0:
        print(f"Epoch [{epoch}/{num_epochs}], Loss: {loss.item():.4f}, Val Acc: {val_acc:.4f}")

#重新训练最终模型
X_train=X_train.astype(np.float32)
X_fulltrain=torch.tensor(X_train,dtype=torch.float32)
y_train=y_train.astype(np.float32).reshape(-1,1)
y_fulltrain=torch.tensor(y_train,dtype=torch.float32)
for epoch in range(200):
    model.train()
    optimizer.zero_grad()
    outputs=model(X_fulltrain)
    loss=criterion(outputs,y_fulltrain)
    loss.backward()
    optimizer.step()
torch.save(model.state_dict(),'final_titanic_model.pth')

#模型评估
model.eval()
start=time.perf_counter()
X_test=X_test.astype(np.float32)
X_test=torch.FloatTensor(X_test)
with torch.no_grad():
    test_outputs=model(X_test)
    test_preds=(test_outputs>=0.5).float().numpy().flatten()
end=time.perf_counter()
print(f"\n测试集预测完成,耗时 {end - start:.4f} 秒")

#性能评估
model.eval()
with torch.no_grad():
    val_outputs=model(X_val_tensor)
    val_preds=(val_outputs>=0.5).float().numpy().flatten()
val_acc=accuracy_score(y_val,val_preds)
val_f1=f1_score(y_val,val_preds)
print(f"验证集准确率: {val_acc:.4f}")
print(f"验证集F1-Score: {val_f1:.4f}")