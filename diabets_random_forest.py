import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("diabetes.csv")

# Select features (X) and target (y)
X = df.loc[:, "Pregnancies":"Age"]
y = df["Outcome"]

# Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, test_size=0.3)

accuracy_list = []
# Train Random Forest with different n_estimators and record accuracy
for i in range(100, 501, 100):
    rfc = RandomForestClassifier(n_estimators=i, random_state=42)
    rfc.fit(X_train, y_train)
    y_pred = rfc.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    accuracy_list.append(accuracy)

# Find the highest accuracy achieved
max_accuracy = max(accuracy_list)
print("Max Accuracy:", max_accuracy)

# Get feature importances from the last model
importances = rfc.feature_importances_
feature_names = X.columns

# Plot feature importances
plt.figure(figsize=(10,6))
plt.barh(feature_names, importances, color='skyblue')
plt.xlabel("Feature Importance")
plt.title("Random Forest Feature Importances")
plt.show()



