from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import pandas as pd
import pickle

data = fetch_california_housing()
df = pd.DataFrame(data=data.data,columns=data.feature_names)
df['target'] = data.target

X = df.drop('target',axis =1)
Y = df['target']
X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.2,random_state=42)

model = LinearRegression()
model.fit(X_train,Y_train)


with open('house_price_model.pkl','wb') as f:
    pickle.dump(model,f)
with open('features.pkl','wb') as f:
    pickle.dump(X.columns.tolist(),f)
