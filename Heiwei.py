import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
df = pd.read_csv("height-weight.csv")
df = df.drop(columns=['Index'], errors='ignore')
X = df[['Height(Inches)']]
y = df['Weight(Pounds)']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))
new_person = pd.DataFrame([{'Height(Inches)': 70}])
prediction = model.predict(new_person)
print("Predicted Weight:", prediction[0], "Pounds")
