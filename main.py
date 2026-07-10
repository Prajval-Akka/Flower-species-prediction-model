from zipfile import ZipFile
dataset="/content/iris.zip"
with ZipFile(dataset,"r") as ds:
  ds.extractall()

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import LabelEncoder

data=pd.read_csv("iris.data")
data.columns=['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']
df=pd.read_csv("bezdekIris.data")
df.columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']
final=pd.concat([data,df])

X = final[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']]
Y = final["species"]
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

le=LabelEncoder()
Y_train=le.fit_transform(Y_train)
Y_test=le.transform(Y_test)

#MODEL TRAINING

model=keras.Sequential([
    keras.layers.Flatten(input_shape=(4,)),
    keras.layers.Dense(128,activation="relu"),
    keras.layers.Dense(64,activation="relu"),
    keras.layers.Dense(3,activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(X_train,Y_train,epochs=10)

#MODEL EVALUATION THROUGH USER INPUT

sl=float(input("Enter the sepal_length: "))
sw=float(input("Enter the sepal_width: "))
pl=float(input("Enter the petal_length: "))
pw=float(input("Enter the petal_width: "))

input_data = np.array([[sl, sw, pl, pw]])
prediction = model.predict(input_data)
predicted_class_index = np.argmax(prediction)
predicted_species = le.inverse_transform([predicted_class_index])
print(f"The predicted species is: {predicted_species[0]}")