import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Load data
df = pd.read_csv("data/processed/preprocessed_spam.csv")

df = df.dropna(subset=["message"])
df["message"] = df["message"].astype(str)

X = df["message"]
y = df["label"]

# Convert labels
y = y.map({"ham": 0, "spam": 1})

# TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load models
lr = joblib.load("models/logistic_regression.pkl")
rf = joblib.load("models/random_forest.pkl")
xgb = joblib.load("models/xgboost.pkl")
models = {
    "Logistic Regression": lr,
    "Random Forest": rf,
    "XGBoost": xgb
}

for name, model in models.items():

    pred = model.predict(X_test)

    print(f"\n{name}")
    print("-" * 30)
    print("Accuracy :", accuracy_score(y_test, pred))
    print("Precision:", precision_score(y_test, pred))
    print("Recall   :", recall_score(y_test, pred))
    print("F1 Score :", f1_score(y_test, pred))