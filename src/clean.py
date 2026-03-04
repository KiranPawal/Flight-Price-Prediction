import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df=pd.read_csv("D:/Flight Price Prediction/Data/airlines_flights_data.csv")
print(df)
print(df.shape)
df.dropna(inplace=True)
print(df.isnull().sum())

print(df.duplicated())   #remove duplicates
df.drop_duplicates(inplace=True)
print(df)
print(df.columns)

#target variable in graph
sns.histplot(df["price"], bins=30, kde=True)
plt.title("Price Distribution")
plt.show()

#remove outliers from target variable
sns.displot(df["price"])
min_range=df["price"].mean()-(3*df["price"].std())
max_range=df["price"].mean()+(3*df["price"].std())
print(min_range,max_range)
df=df[df["price"]<=max_range]

#seperate the all input features from the dataset and output features
inputs=df[['airline','source_city', 'departure_time','arrival_time', 'destination_city', 'class']]
target=df[['price']]
print(inputs)
print(target)



print(inputs["airline"].unique())
print(inputs["departure_time"].unique())
print(inputs["class"].unique())
print(inputs["arrival_time"].unique())
print(inputs["source_city"].unique())



sns.histplot(target["price"], bins=30, kde=True)
plt.title("Price Distribution")
plt.show()

print(inputs.shape)
print(target.shape)