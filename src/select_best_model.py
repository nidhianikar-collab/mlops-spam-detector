import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

# Load dataset
df = pd.read_csv("data/processed/preprocessed_spam.csv")

df = df.dropna(subset=["message"])
df["message"] = df["message"].astype(str)

X = df["message"]
y = df["label"]

y = y.map({"ham": 0, "spam": 1})

# TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load models
lr = joblib.load("models/logistic_regression.pkl")
rf = joblib.load("models/random_forest.pkl")

# Calculate F1 scores
lr_f1 = f1_score(y_test, lr.predict(X_test))
rf_f1 = f1_score(y_test, rf.predict(X_test))

if lr_f1 > rf_f1:
    best_model = lr
    best_name = "Logistic Regression"
    best_score = lr_f1
else:
    best_model = rf
    best_name = "Random Forest"
    best_score = rf_f1

xgb = joblib.load("models/xgboost.pkl")
xgb_f1 = f1_score(y_test, xgb.predict(X_test))
scores = {
    "Logistic Regression": (lr, lr_f1),
    "Random Forest": (rf, rf_f1),
    "XGBoost": (xgb, xgb_f1)
}
best_name = max(scores, key=lambda k: scores[k][1])
best_model = scores[best_name][0]
best_score = scores[best_name][1]

joblib.dump(best_model, "models/best_model.pkl")

print(f"Best Model: {best_name}")
print(f"F1 Score: {best_score:.4f}")
print("Saved as models/best_model.pkl")