from sklearn.preprocessing import StandardScaler
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split  
from sklearn.linear_model import LinearRegression    
from sklearn.metrics import mean_squared_error, r2_score
housing = fetch_california_housing()
X = housing.data
y = housing.target  
scaler = StandardScaler()
X = scaler.fit_transform(X)
print(f"特征矩阵 X 的形状: {X.shape}")  
print(f"目标值 y 的形状: {y.shape}")
print(f"共有 {X.shape[0]} 个样本，{X.shape[1]} 个特征")
print("\n特征名称:")
print(housing.feature_names)


X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
'''
print(f"训练集特征形状: {X_train.shape}")
print(f"测试集特征形状: {X_test.shape}")
print(f"训练集目标形状: {y_train.shape}")
print(f"测试集目标形状: {y_test.shape}")
'''
model=LinearRegression()
model.fit(X_train,y_train)

y_pred = model.predict(X_test)
mse=mean_squared_error(y_test,y_pred)
r2 = r2_score(y_test, y_pred)
print(f"均方误差 (MSE): {mse:.4f}")
print(f"决定系数 (R²): {r2:.4f}")

plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('True Price')
plt.ylabel('Predicted Price')
plt.title(f'True Price vs Predicted Price (R²={r2:.3f})')
plt.grid(True)
plt.tight_layout()
plt.show()

#如果模型完美，所有点都在红色虚线上（y=x）。点越接近这条线，说明模型预测得越好。