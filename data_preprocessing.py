import pandas as pd
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK resources (first time only)
nltk.download('stopwords')
nltk.download('wordnet')

# Load dataset
df = pd.read_csv("dataset/Resume.csv")

# Text Cleaning Function
def clean_resume(text):

    # Remove HTML tags
    text = re.sub(r'<.*?>', ' ', str(text))

    # Remove URLs
    text = re.sub(r'http\S+|www\S+', ' ', text)

    # Remove Email IDs
    text = re.sub(r'\S+@\S+', ' ', text)

    # Remove Phone Numbers
    text = re.sub(r'\+?\d[\d\s\-]{8,15}', ' ', text)

    # Remove Special Characters
    text = re.sub(r'[^a-zA-Z ]', ' ', text)

   # Convert to lowercase
text = text.lower()

# Remove extra spaces
text = re.sub(r'\s+', ' ', text).strip()

return text

# Apply cleaning on Resume_html
df["clean_resume"] = df["Resume_html"].apply(clean_resume)

# Stopword Removal
stop_words = set(stopwords.words('english'))

def remove_stopwords(text):
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

df["clean_resume"] = df["clean_resume"].apply(remove_stopwords)

# Lemmatization
lemmatizer = WordNetLemmatizer()

def lemmatize_text(text):
    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words]
    return " ".join(words)

df["clean_resume"] = df["clean_resume"].apply(lemmatize_text)

# Save cleaned dataset
df.to_csv("dataset/cleaned_resume.csv", index=False)

print("Data Cleaning Completed Successfully!")
print("Cleaned Dataset Shape:", df.shape)

print("\nSample Cleaned Resume:")
print(df["clean_resume"].iloc[0][:500])