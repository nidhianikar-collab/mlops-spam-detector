import joblib

# Load model and vectorizer
model = joblib.load("models/best_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

while True:
    message = input("Enter a message: ")

    message_vector = vectorizer.transform([message])

    prediction = model.predict(message_vector)[0]

    if prediction == 1:
        print("SPAM")
    else:
        print("HAM")