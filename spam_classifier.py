import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Kleine voorbeeld dataset
data = {
    "text": [
        "Win a free iPhone now",
        "Limited offer just for you",
        "Hey how are you doing",
        "Let's meet tomorrow",
        "Claim your free prize now",
        "Are you coming tonight"
    ],
    "label": [1, 1, 0, 0, 1, 0]  # 1 = spam, 0 = not spam
}

df = pd.DataFrame(data)

# Tekst omzetten naar cijfers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["text"])
y = df["label"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

# Model trainen
model = MultinomialNB()
model.fit(X_train, y_train)

# Voorspellen
predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))

# Test eigen zin
test_message = ["Free money now"]
test_vector = vectorizer.transform(test_message)
prediction = model.predict(test_vector)

print("Prediction (1=Spam, 0=Not Spam):", prediction[0])