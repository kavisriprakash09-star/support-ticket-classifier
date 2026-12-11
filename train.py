import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

df = pd.read_csv("data/customer_support_tickets.csv")

subject = df["Ticket Subject"].fillna("")
description = df["Ticket Description"].fillna("")
df["text"] = (subject + " " + description).str.strip()
df = df.dropna(subset=["Ticket Type"])
df = df[df["text"] != ""]

X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["Ticket Type"],
    test_size=0.2,
    random_state=42,
    stratify=df["Ticket Type"],
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", max_features=10000)),
    ("clf", LogisticRegression(max_iter=1000)),
])

model.fit(X_train, y_train)
preds = model.predict(X_test)

acc = accuracy_score(y_test, preds)
f1 = f1_score(y_test, preds, average="weighted")

print(f"Accuracy: {acc:.4f}")
print(f"Weighted F1-score: {f1:.4f}")
print("\nCategories:", sorted(df["Ticket Type"].unique().tolist()))

joblib.dump(model, "ticket_classifier.joblib")
print("\nSaved model to ticket_classifier.joblib")
