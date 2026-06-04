import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 📁 Load dataset
df = pd.read_csv("Housing.csv")

# 🔁 Convert yes/no to 0/1
binary_cols = [
    "mainroad", "guestroom", "basement",
    "hotwaterheating", "airconditioning", "prefarea"
]

for col in binary_cols:
    df[col] = df[col].map({"yes": 1, "no": 0})

# 🎯 One-hot encoding for furnishingstatus
df = pd.get_dummies(df, columns=["furnishingstatus"], drop_first=True)

# 🧹 Features & target
X = df.drop("price", axis=1)
y = df["price"]

# ✂️ Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 🤖 Model
model = LinearRegression()
model.fit(X_train, y_train)

# 🔮 Predictions
y_pred = model.predict(X_test)

# 📊 Evaluation
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score:", r2_score(y_test, y_pred))

# 🏡 Predict new house
# 🏡 Correct way to predict new house
new_house = pd.DataFrame(np.zeros((1, len(X.columns))), columns=X.columns)

# Fill values properly
new_house["area"] = 7420
new_house["bedrooms"] = 4
new_house["bathrooms"] = 2
new_house["stories"] = 3
new_house["mainroad"] = 1
new_house["guestroom"] = 0
new_house["basement"] = 0
new_house["hotwaterheating"] = 0
new_house["airconditioning"] = 1
new_house["parking"] = 2
new_house["prefarea"] = 1

# If furnishing columns exist, handle safely
if "furnishingstatus_semi-furnished" in new_house.columns:
    new_house["furnishingstatus_semi-furnished"] = 0
if "furnishingstatus_unfurnished" in new_house.columns:
    new_house["furnishingstatus_unfurnished"] = 0

predicted_price = model.predict(new_house)

print("Predicted Price:", predicted_price[0])