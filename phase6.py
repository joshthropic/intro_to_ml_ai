import pandas as pd, joblib, sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
import joblib


train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(
        max_iter=1000, class_weight="balanced")),
])
model.fit(train.text, train.label)

pred = model.predict(test.text)
print(classification_report(test.label, pred, digits=3))
print(confusion_matrix(test.label, pred, labels=["ham", "spam"]))

joblib.dump(model, "spam_model.joblib")
loaded = joblib.load("spam_model.joblib")
assert (loaded.predict(test.text) == pred).all()
print("scikit-learn", sklearn.__version__)


model = joblib.load("spam_model.joblib")
message = input("SMS: ")
print(model.predict([message])[0])