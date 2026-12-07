# Prompt Injection Detector

A personal machine learning project that detects prompt injection attacks on LLM applications, and tests whether detectors still work on data that differs from their training data.

Status: **v1 done (December 2026)**. Versions 2 to 5 are planned.

## Research question
Do simple prompt injection detectors still work on data that differs from their training data?

## v1 results

| Model | Test data | Accuracy | Attack recall | Attack precision |
|---|---|---:|---:|---:|
| Keyword rule ("ignore") | toy set, 40 prompts | 0.55 | 0.20 | 0.67 |
| Bag-of-words + Logistic Regression | own random split of deepset train (137 rows) | 0.92 | 0.82 | 0.95 |
| Bag-of-words + Logistic Regression | deepset official test (116 rows) | 0.78 | 0.60 | 0.97 |

Attack recall dropped from 0.82 to 0.60 on the official test set. Missed attacks were often in German or Spanish, contained typos, or were added to the end of a normal question.

## Files
- `baseline.py`: keyword rule on the toy set
- `train_lr.py`: bag-of-words + logistic regression on deepset
- `results.py`: chart of recall and precision (`results/recall_precision.png`)
- `notes/learning-log.md`: what I learned and did
- `data/README.md`: dataset sources and licenses

## How to run
```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python baseline.py
python train_lr.py
```

## Versions
| Version | Status | What it adds |
|---|---|---|
| v1 | Done (Dec 2026) | Keyword baseline; bag-of-words + logistic regression; deepset dataset |
| v2 | Planned (Jan 2027) | TF-IDF and character n-grams |
| v3 | Planned (Jan to Feb 2027) | Small PyTorch network; fine-tuned DistilBERT |
| v4 | Planned (Feb 2027) | Cross-dataset test: train on deepset, test on SPML |
| v5 | Planned (end of Feb 2027) | Clean code, full results, final README |

## Limitations
Small dataset, one model type so far, labels not checked by hand, and the toy set was written with help.
