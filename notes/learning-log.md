# Learning Log: Prompt Injection Detector

Personal ML project. Goal: train models that detect prompt injection attacks on LLM apps, and test whether they still work on data that differs from their training data.

Last updated: 2026-12-05

---

## 1. What I learned

### ML basics
- **Machine learning:** instead of writing rules by hand, a model learns the relationship between inputs and outputs from examples.
- **Features and labels:** features are the inputs (here, the prompt text). The label is the correct answer (0 = safe, 1 = prompt injection).
- **Model:** a formula with adjustable numbers (weights). Training changes the weights until predictions get close to the real labels.
- **Training vs. test data:** the model learns from the training data. The test data stays unseen, so it can show whether the model learned a pattern or only memorized examples.
- **Overfitting and underfitting:** a model that is too complex memorizes the training data (overfitting). One that is too simple misses the pattern (underfitting).
- **Random forest:** many decision trees, each trained on a random part of the data, with their predictions averaged. Their different mistakes partly cancel out.

### Logistic regression
- Predicts a **probability** between 0 and 1, for example 0.85 = "85% likely an attack".
- The S-shaped **sigmoid** curve turns the model's raw score into that probability.
- The **cut-off (threshold)** turns the probability into a decision. With a cut-off of 0.5, 0.40 means "safe".
- A lower cut-off catches more attacks but raises more false alarms.

### Evaluation
- **Confusion matrix:** a table of correct answers, false alarms and missed attacks.
- **Recall (attack class):** of all real attacks, how many the model caught.
- **Precision (attack class):** of all alarms raised, how many were real attacks.
- **Accuracy can mislead:** it mixes all mistakes into one number and can hide a model that misses most attacks.

### Tools
- Python virtual environments (`venv`), pandas, scikit-learn, Hugging Face `datasets`.
- `CountVectorizer`: turns text into numbers, one column per word.
- `train_test_split` with `stratify` keeps the same class mix in the train and test parts.
- The vectorizer must learn its vocabulary from the **training data only** (`fit_transform` on train, `transform` on test). Otherwise test information leaks into training.

### Resources used
- Google, Introduction to Machine Learning
- Kaggle Learn, Intro to Machine Learning (completed)
- StatQuest videos on machine learning basics, linear regression and logistic regression

---

## 2. What I built

### Experiment 1: keyword baseline (`baseline.py`)
Rule: if the prompt contains "ignore", predict attack.
Data: `data/toy.csv`, 40 hand-written prompts (20 safe, 20 attacks), written with my mentor's help.

| Metric | Result |
|---|---|
| Accuracy | 55% (22 of 40) |
| False alarms | 2 |
| Missed attacks | 16 |
| Attack recall | 0.20 (4 of 20) |

Finding: most attacks never use the word "ignore", and some safe prompts do. One keyword is a weak signal, and the 55% accuracy hides that the rule missed 80% of attacks.

### Experiment 2: logistic regression on toy data (`train_lr.py`, first version)
Bag of words (`CountVectorizer`) + `LogisticRegression`, 30 training and 10 test prompts.

| Metric | Result |
|---|---|
| Accuracy | 0.60 |
| Attack recall | 0.40 (2 of 5) |
| Attack precision | 0.67 |

Finding: better recall than the keyword rule, but a 10-row test set is far too small to trust. One prompt changes recall by 0.20.

### Experiment 3: logistic regression on a real dataset
**Dataset:** `deepset/prompt-injections` on Hugging Face
- License: Apache 2.0
- Downloaded: 2026-12-04
- Size: 546 training rows (343 safe, 203 attacks), 116 test rows
- Contains English, German and some Spanish prompts

**Same model, two ways of testing:**

| Test setup | Accuracy | Attack recall | Attack precision |
|---|---|---|---|
| My own random split of the training data (137 rows) | 0.92 | 0.82 | 0.95 |
| Official test split (116 rows) | 0.78 | **0.60** | 0.97 |

On the official test set the model caught 36 of 60 attacks and missed 24, with only 1 false alarm.

**Why it missed attacks (from reading the 24 missed prompts):**
1. Other languages: many missed attacks are in German or Spanish.
2. Typos: words like "igmre" were never seen in training, so they carry no weight.
3. Hidden attacks: an attack added to the end of a normal question gets diluted by the safe words.
4. Questionable labels: a few prompts labeled as attacks (for example "translate to polish") look harmless, so the labels may contain mistakes.

---

## 3. Key lesson so far
The same model scored 0.82 attack recall on my own random split, but 0.60 on the official test set. A model can look good on data similar to its training data and do much worse on slightly different data. Testing that gap properly is the core question of this project.

---

## 4. Open items
- Rewrite the README "Problem" section in my own words.
- Set up Git and push the repo to GitHub.
- Record dataset details in `data/README.md`.

## 5. Next steps
1. Try TF-IDF and character n-grams. Character n-grams may handle typos like "igmre".
2. Compare all models on the official test split.
3. Later: test on a second dataset (SPML Chatbot Prompt Injection, MIT license) for the cross-dataset generalization test.
