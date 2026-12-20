
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix
)

# Step 1: Load Dataset
df = pd.read_csv("dataset.csv")

print("Dataset:")
print(df.head())

# Step 2: Separate Features and Target
X = df.drop("Target", axis=1)
y = df["Target"]

# Step 3: Convert Categorical Data
X = pd.get_dummies(X, drop_first=True)

# Step 4: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 5: Train Logistic Regression
model1 = LogisticRegression(max_iter=1000)
model1.fit(X_train, y_train)

# Step 6: Train Decision Tree
model2 = DecisionTreeClassifier(random_state=42)
model2.fit(X_train, y_train)

# Step 7: Make Predictions
pred1 = model1.predict(X_test)
pred2 = model2.predict(X_test)

# Step 8: Evaluate Models
print("\nLogistic Regression Results")
print("Accuracy:", accuracy_score(y_test, pred1))
print("Precision:", precision_score(y_test, pred1, zero_division=0))
print("Recall:", recall_score(y_test, pred1, zero_division=0))
print("Confusion Matrix:\n", confusion_matrix(y_test, pred1))

print("\nDecision Tree Results")
print("Accuracy:", accuracy_score(y_test, pred2))
print("Precision:", precision_score(y_test, pred2, zero_division=0))
print("Recall:", recall_score(y_test, pred2, zero_division=0))
print("Confusion Matrix:\n", confusion_matrix(y_test, pred2))

# Step 9: Compare Models
results = pd.DataFrame({
    "Model": ["Logistic Regression", "Decision Tree"],
    "Accuracy": [
        accuracy_score(y_test, pred1),
        accuracy_score(y_test, pred2)
    ]
})

print("\nModel Comparison:")
print(results)

print("\nModel Training Completed Successfully!")
