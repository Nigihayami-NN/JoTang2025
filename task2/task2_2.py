import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

iris=load_iris()
X=iris.data
y=iris.target

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
scaler=StandardScaler()  #标准化
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)

model=LogisticRegression(max_iter=200,multi_class='multinomial',random_state=42)
model.fit(X_train,y_train)
y_pred=model.predict(X_test)
print("真实标签:", y_test)
print("预测标签:", y_pred)
y_pred_proba = model.predict_proba(X_test)  #用predict_proba函数获取预测概率（现学的嘿嘿）
'''
for i, (true, pred, prob) in enumerate(zip(y_test, y_pred, y_pred_proba)):
    print(f"样本{i+1}: 真实={iris.target_names[true]}, 预测={iris.target_names[pred]}, 概率={prob}")
'''
correct=np.sum(y_test==y_pred)
total=len(y_test)
accuracy=correct/total
print(f"准确率：{accuracy:.4f}")

cm=confusion_matrix(y_test,y_pred)
print("混淆矩阵")
print(cm)

for i,class_name in enumerate(iris.target_names):
    true_positive=cm[i,i]
    total_true=np.sum(cm[i,:])
    class_accuracy = true_positive / total_true
    print(f"{class_name}: accuracy = {class_accuracy:.3f}")

'''
count = cm[i, j]：这行代码从混淆矩阵 cm 中获取第 i 行第 j 列的值，并将其赋值给变量 count。
由于混淆矩阵本身就是用来记录这些计数信息的，因此这里的 count 就直接代表了将真实类别为 iris.target_names[i] 的样本预测为 iris.target_names[j] 的次数。
eg:[[10  5  3]
   [ 3  8  4]
   [ 1  2  9]]
cm[0, 0] 将是 10，表示真实类别为 Setosa 的样本被正确预测为 Setosa 的数量。
cm[0, 1] 将是 5，表示真实类别为 Setosa 的样本被错误预测为 Versicolor 的数量。
cm[0, 2] 将是 3，表示真实类别为 Setosa 的样本被错误预测为 Virginica 的数量。
'''