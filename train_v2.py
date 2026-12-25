from datasets import load_dataset
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score

ds = load_dataset("deepset/prompt-injections")
train = ds["train"].to_pandas()
test = ds["test"].to_pandas()

# Three ways to turn text into numbers. Only this part changes.
vectorizers = {
    "v1 word counts":  CountVectorizer(),
    "v2 word TF-IDF":  TfidfVectorizer(),
    "v2 char n-grams": TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)),
}

for name, vec in vectorizers.items():
    X_train = vec.fit_transform(train["text"])
    X_test = vec.transform(test["text"])

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, train["label"])
    pred = model.predict(X_test)

    print(f"{name:16} "
          f"acc={accuracy_score(test['label'], pred):.2f}  "
          f"recall={recall_score(test['label'], pred):.2f}  "
          f"precision={precision_score(test['label'], pred):.2f}")