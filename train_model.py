import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report ,confusion_matrix
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_resume.csv")

print("\nCategory Distribution:")
print(df["Category"].value_counts())

# Remove rows where clean_resume is empty
df = df.dropna(subset=["clean_resume"])

# Features and target
X = df["clean_resume"]
y = df["Category"]

# Convert text into numbers
vectorizer = TfidfVectorizer(stop_words="english",max_features=10000,ngram_range=(1,2))

X_vectorized = vectorizer.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
model = LinearSVC(random_state=42,class_weight="balanced")
model.fit(X_train, y_train)
# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)

fig, ax = plt.subplots(figsize=(12, 12))
disp.plot(ax=ax)

plt.title("Resume Classification Confusion Matrix")
plt.savefig("confusion_matrix.png", bbox_inches="tight")
plt.show()

print("\nConfusion Matrix:")
print(cm)

# Save model and vectorizer
joblib.dump(model, "models/resume_classifier.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")

print("Model saved successfully!")