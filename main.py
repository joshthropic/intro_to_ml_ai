# import pandas as pd

# df = pd.read_csv("sms_mock.csv")
# print(df.shape)
# print(df.head(10))

# print(df.isna().sum())
# blank = df.text.fillna("x").str.strip().eq("")
# print("Blank text:", blank.sum())

# print(df.label.value_counts(dropna=False))
# print([repr(x) for x in df.label.unique()])

# print("Exact duplicate rows:", df.duplicated().sum())
# print("Repeated texts:", df.text.dropna().duplicated().sum())
# print(df[df.text.notna() & df.text.duplicated(keep=False)]
#       .sort_values("text").head(10))

# clean_labels = df.label.str.strip().str.lower()
# print(clean_labels.value_counts(normalize=True) * 100)

# import pandas as pd

# df = pd.read_csv("sms_mock.csv")
# clean = df.copy()
# print("Start:", len(clean))

# clean["label"] = clean["label"].str.strip().str.lower()
# clean["text"] = clean["text"].str.strip()

# clean = clean.dropna(subset=["label", "text"])
# clean = clean[clean["text"] != ""]
# print("After missing/blank:", len(clean))

# labels_per_text = clean.groupby("text")["label"].nunique()
# print("Conflicting texts:", (labels_per_text > 1).sum())

# clean = clean.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)
# print("After duplicates:", len(clean))

# assert clean[["label", "text"]].notna().all().all()
# assert set(clean["label"]) == {"ham", "spam"}
# assert not clean["text"].duplicated().any()

# print(clean["label"].value_counts())
# print((clean["label"].value_counts(normalize=True) * 100).round(1))
# clean.to_csv("sms_clean.csv", index=False)


# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.dummy import DummyClassifier
# from sklearn.metrics import (accuracy_score, precision_score,
#     recall_score, f1_score, confusion_matrix)

# df = pd.read_csv("sms_clean.csv")
# X, y = df["text"], df["label"]

# X_train, X_temp, y_train, y_temp = train_test_split(
#     X, y, test_size=0.30, stratify=y, random_state=42)
# X_val, X_test, y_val, y_test = train_test_split(
#     X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42)

# for name, part in [("train", y_train), ("val", y_val), ("test", y_test)]:
#     print(name, len(part), part.value_counts().to_dict())

# assert not set(X_train) & set(X_val)
# assert not set(X_train) & set(X_test)
# assert not set(X_val) & set(X_test)

# for name, X_part, y_part in [("train", X_train, y_train),
#         ("val", X_val, y_val), ("test", X_test, y_test)]:
#     pd.DataFrame({"text": X_part, "label": y_part}).to_csv(
#         f"{name}.csv", index=False)
    
#     baseline = DummyClassifier(strategy="most_frequent")
# baseline.fit(X_train, y_train)
# pred = baseline.predict(X_val)

# print("Accuracy:", accuracy_score(y_val, pred))
# print("Precision:", precision_score(
#     y_val, pred, pos_label="spam", zero_division=0))
# print("Recall:", recall_score(y_val, pred, pos_label="spam"))
# print("F1:", f1_score(y_val, pred, pos_label="spam"))
# print(confusion_matrix(y_val, pred, labels=["ham", "spam"]))


# import pandas as pd
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.linear_model import LogisticRegression
# from sklearn.pipeline import Pipeline
# from sklearn.metrics import classification_report, confusion_matrix

# train = pd.read_csv("train.csv")
# val = pd.read_csv("val.csv")

# model = Pipeline([
#     ("tfidf", TfidfVectorizer()),
#     ("classifier", LogisticRegression(max_iter=1000)),
# ])
# model.fit(train["text"], train["label"])

# for name, data in [("TRAIN", train), ("VALIDATION", val)]:
#     pred = model.predict(data["text"])
#     print(name)
#     print(classification_report(
#         data["label"], pred, digits=3, zero_division=0))
#     print(confusion_matrix(
#         data["label"], pred, labels=["ham", "spam"]))
    
#     spam_i = list(model.classes_).index("spam")
# for msg in ["You have won a prize. Claim it now!",
#             "Can you buy me a coffee after your work?"]:
#     print(msg, model.predict([msg])[0],
#           model.predict_proba([msg])[0][spam_i])

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (precision_score, recall_score,
    f1_score, confusion_matrix)

train = pd.read_csv("train.csv")
val = pd.read_csv("val.csv")

def build(tfidf=None, clf=None):
    return Pipeline([
        ("tfidf", TfidfVectorizer(**(tfidf or {}))),
        ("classifier", LogisticRegression(
            max_iter=1000, **(clf or {})))])

base = build().fit(train.text, train.label)
spam_i = list(base.classes_).index("spam")
result = val.assign(
    pred=base.predict(val.text),
    p_spam=base.predict_proba(val.text)[:, spam_i])
pd.set_option("display.max_colwidth", None)
print(result[result.label != result.pred].to_string())


experiments = {
    "original": build(),
    "bigrams": build(tfidf={"ngram_range": (1, 2)}),
    "balanced": build(clf={"class_weight": "balanced"}),
    "C=10": build(clf={"C": 10}),
}
for name, model in experiments.items():
    model.fit(train.text, train.label)
    pred = model.predict(val.text)
    print(name,
      precision_score(val.label, pred, pos_label="spam"),
      recall_score(val.label, pred, pos_label="spam"),
      f1_score(val.label, pred, pos_label="spam"))
    print(confusion_matrix(
        val.label, pred, labels=["ham", "spam"]))