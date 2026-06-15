import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import joblib

# Load dataset
df = pd.read_csv("data/processed/preprocessed_spam.csv")

# Remove null messages
df = df.dropna(subset=["message"])

# Convert message column to string
df["message"] = df["message"].astype(str)

# Features and target
X = df["message"]
y = df["label"]

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(X)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Save vectorizer
joblib.dump(vectorizer, "models/vectorizer.pkl")

print("TF-IDF Feature Engineering Complete")
print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")
print("Vectorizer saved successfully!")