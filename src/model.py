import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from encoding import target,inputs

print(inputs)
print(target)

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(inputs,target,test_size=0.2,random_state=2550)
print(x_train)
print(y_train)

#model train using the decision tree
from sklearn.tree import DecisionTreeRegressor
model=DecisionTreeRegressor(criterion='squared_error')
model.fit(x_train,y_train)

#train the model using the random forest regression
from sklearn.ensemble import RandomForestRegressor
model2 = RandomForestRegressor(
    n_estimators=100,                 #Meaning: Number of trees in your forest.
    max_depth=15,                   #Maximum depth (number of splits) of each tree.
    random_state=20                   #Meaning: Seed for the random number generator used by the algorithm.
)
# Train model
model2.fit(x_train, y_train)

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

y_pred = model.predict(x_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5

print("R2 Score of tree:", r2)
print("MAE of tree:", mae)
print("MSE of tree:", mse)
print("RMSE of tree:", rmse)

print("Train Score tree:", model.score(x_train, y_train))
print("Test Score tree:", model.score(x_test, y_test))


y_pred2 = model2.predict(x_test)
r2_forest= r2_score(y_test, y_pred2)
mae_forest= mean_absolute_error(y_test, y_pred2)
mse_forest= mean_squared_error(y_test, y_pred2)
rmse_forset= mse_forest ** 0.5

print("R2 Score of forest:", r2_forest)
print("MAE of forest:", mae_forest)
print("MSE of forest:", mse_forest)
print("RMSE of forest:", rmse_forset)

print("Train Score forest:", model2.score(x_train, y_train))
print("Test Score forest:", model2.score(x_test, y_test))
