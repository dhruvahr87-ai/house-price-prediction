[house prediction.py](https://github.com/user-attachments/files/26867646/house.prediction.py)
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. Create a dummy dataset
data = {
    'sq_ft': [12900,14200,13450],
    'bedrooms': [1,1,1],
    'size': [ 660,670,670],
    'price': [85 lacs,95 lacs,90 lacs]
}

df = pd.DataFrame(data)

# 2. Split features (X) and target (y)
X = df[['sq_ft', 'bedrooms','size']]
y = df['price']

# 3. Split into Training and Testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Initialize and Train the Model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Make Predictions
y_pred = model.predict(X_test)

# 6. Evaluate the Model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error: {mse:.2f}")
print(f"R-squared Score: {r2:.2f}")

# 7. Predict for a new house
# Example: 2200 sq ft, 3 bedrooms, 7 years old
new_house = np.array([[2200, 3, 7]])
prediction = model.predict(new_house)
print(f"\nPredicted price for the new house: ${prediction[0]:,.2f}")
