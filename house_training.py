import pandas as pd
import sklearn.linear_model as lm
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error,r2_score
import math
import joblib
mydata = pd.read_csv("Boston.csv")
x = mydata[["crim","zn","indus","chas","nox","rm","age","dis","rad","tax","ptratio","black","lstat"]]
y = mydata[["medv"]]
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.3)
print(x_train)
print(y_train)
model = lm.LinearRegression()
model.fit(x_train,y_train)
y_pred = model.predict(x_test)
print("MSE:",mean_squared_error(y_pred,y_test))
print("RMSE:",math.sqrt(mean_squared_error(y_pred,y_test)))
print("R2 score:",r2_score(y_pred,y_test))
joblib.dump(model,"Boston_model.pkl")
print("Training is complete and model is created")