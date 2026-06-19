#Category Distribution (Bar Graph)

import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("dataset/cleaned_resume.csv")

df = df.dropna(subset=["clean_resume"])

plt.figure(figsize=(12,6))

df["Category"].value_counts().plot(kind="bar")

plt.title("Resume Category Distribution")
plt.xlabel("Category")
plt.ylabel("Number of Resumes")

plt.tight_layout()
plt.savefig("category_distribution.png")

plt.show()

#Histogram

df["resume_length"] = df["clean_resume"].apply(len)

plt.figure(figsize=(10,6))

plt.hist(df["resume_length"], bins=30)

plt.title("Resume Length Distribution")
plt.xlabel("Resume Length")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig("resume_length_distribution.png")

plt.show()

#Pie Chart
category_counts = df["Category"].value_counts()

plt.figure(figsize=(10,10))

plt.pie(
    category_counts,
    labels=category_counts.index,
    autopct="%1.1f%%"
)

plt.title("Resume Category Percentage Distribution")

plt.savefig("category_pie_chart.png")

plt.show()

#Top 10 Categories graph
top_categories = df["Category"].value_counts().head(10)

plt.figure(figsize=(10,6))

top_categories.plot(kind="barh")

plt.title("Top 10 Resume Categories")
plt.xlabel("Count")

plt.tight_layout()

plt.savefig("top_10_categories.png")

plt.show()

#Box Plot
import numpy as np

top5 = df["Category"].value_counts().head(5).index

box_data = []

for category in top5:
    lengths = df[df["Category"] == category]["resume_length"]
    box_data.append(lengths)

plt.figure(figsize=(12,6))

plt.boxplot(
    box_data,
    tick_labels=top5
)

plt.title("Resume Length by Category")
plt.ylabel("Resume Length")

plt.xticks(rotation=20)

plt.tight_layout()

plt.savefig("resume_length_boxplot.png")

plt.show()

#Word Cloud
from wordcloud import WordCloud
text = " ".join(df["clean_resume"].astype(str))

wordcloud = WordCloud(
    width=1000,
    height=500,
    background_color="white"
).generate(text)

plt.figure(figsize=(15,8))

plt.imshow(wordcloud)

plt.axis("off")

plt.title("Resume Word Cloud")

plt.savefig("resume_wordcloud.png")

plt.show()