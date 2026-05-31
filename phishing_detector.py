from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix

emails = [
    "Click here to win a free iPhone",
    "Your bank account has been suspended",
    "Claim your lottery prize now",
    "Verify your account immediately",
    "Meeting scheduled for tomorrow",
    "Project report attached",
    "Let's have lunch tomorrow",
    "Team meeting at 3 PM"
]

labels = [
    "Phishing",
    "Phishing",
    "Phishing",
    "Phishing",
    "Safe",
    "Safe",
    "Safe",
    "Safe"
]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

X_train, X_test, y_train, y_test = train_test_split(
    X, labels, test_size=0.25, random_state=42
)

model = MultinomialNB()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
cm = confusion_matrix(y_test, predictions, labels=["Phishing", "Safe"])

print("\nConfusion Matrix:")
print(cm)

print("Model Accuracy:", round(accuracy * 100, 2), "%")

user_email = input("\nEnter email content: ")

test_vector = vectorizer.transform([user_email])

prediction = model.predict(test_vector)

print("\nPrediction:", prediction[0])