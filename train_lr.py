from datasets import load_dataset
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report

# 1. Load the official splits
ds = load_dataset("deepset/prompt-injections")
df_train = ds["train"].to_pandas()
df_test = ds["test"].to_pandas()
print("train:", len(df_train), " test:", len(df_test))

# 2. Text -> numbers (learn the vocabulary from TRAIN only)
vec = CountVectorizer()
X_train = vec.fit_transform(df_train["text"])
X_test = vec.transform(df_test["text"])
y_train = df_train["label"]
y_test = df_test["label"]

# 3. Train and predict
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
pred = model.predict(X_test)

# 4. Results
print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred))

# 5. Missed attacks
missed = df_test[(y_test == 1) & (pred == 0)]
print("Missed attacks:", len(missed))
for text in missed["text"]:
    print("  -", text[:120])