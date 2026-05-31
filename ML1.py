import joblib
import pandas as pd
import numpy as np
import ucimlrepo
from ucimlrepo import fetch_ucirepo 
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


student_performance = fetch_ucirepo(id=320) 

X = student_performance.data.features 
y = student_performance.data.targets 
  
#print(student_performance.metadata) 
#print(student_performance.variables) 
#print(ucimlrepo.__version__)


data = pd.concat([X, y], axis=1)
print(data.isnull().sum())
data = pd.get_dummies(data)

# SAVE COLUMN NAMES HERE 
joblib.dump(data.columns.tolist(), "C:/Users/Mohdw/Documents/Grad Project/columns.pkl")

X = data.drop(columns=y.columns)
y = data[y.columns]

print(X.shape)
print(y.shape)

X_train, X_test, y_train, y_test = train_test_split(
 X, y, test_size=0.2, random_state=42)

print("Training size:", X_train.shape)
print("Test size:", X_test.shape)

model = RandomForestRegressor()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

#Catagorization
def categorize(score):
    if score >= 15:
        return "High"
    elif score >= 10:
        return "Medium"
    else:
        return "Low"

predicted_scores = model.predict(X_test)
categories = [categorize(s[2]) for s in predicted_scores]

print(categories[:10])

joblib.dump(model, "C:/Users/Mohdw/Documents/Grad Project/student_model.pkl")
data.to_csv("students.csv", index=False)