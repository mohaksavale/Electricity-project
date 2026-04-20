import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
data = pd.read_csv("electricity_usage.csv")

# Encode city
le = LabelEncoder()
data['City'] = le.fit_transform(data['City'])

# Features & Target
X = data.drop("Electricity_Usage_MWh", axis=1)
y = data["Electricity_Usage_MWh"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Save files
pickle.dump(model, open("electricity_model.pkl", "wb"))
pickle.dump(le, open("label_encoder.pkl", "wb"))

print("Electricity model trained successfully!")