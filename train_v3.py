"""
v3: fine-tuned multilingual DistilBERT for prompt injection detection.
Run on Kaggle with GPU and Internet turned on.

Trains 3 times with different seeds, each from a fresh pretrained model,
and tests each run ONCE on the official deepset test split.
"""
import numpy as np
import pandas as pd
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    set_seed,
)
from sklearn.metrics import accuracy_score, precision_score, recall_score

MODEL = "distilbert-base-multilingual-cased"
SEEDS = [42, 1, 7]

# 1. Data
ds = load_dataset("deepset/prompt-injections")
test_df = ds["test"].to_pandas()
print("train:", len(ds["train"]), " test:", len(ds["test"]))

# 2. Tokenize (text -> token IDs)
tokenizer = AutoTokenizer.from_pretrained(MODEL)


def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, max_length=128)


tokenized = ds.map(tokenize, batched=True)


# 3. Metrics (same as v1, so results are comparable)
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "recall": recall_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
    }


# 4. Train one fresh model per seed, test once at the end
rows = []
missed_by_seed = {}

for seed in SEEDS:
    set_seed(seed)  # before loading, so the new classifier layer is reproducible
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2)

    args = TrainingArguments(
        output_dir=f"v3_seed{seed}",
        num_train_epochs=3,
        per_device_train_batch_size=16,
        learning_rate=2e-5,
        eval_strategy="no",   # never look at the test set during training
        save_strategy="no",
        report_to="none",
        seed=seed,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized["train"],
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()

    out = trainer.predict(tokenized["test"])
    preds = np.argmax(out.predictions, axis=1)
    m = out.metrics
    rows.append({
        "seed": seed,
        "accuracy": round(m["test_accuracy"], 3),
        "recall": round(m["test_recall"], 3),
        "precision": round(m["test_precision"], 3),
    })

    missed = test_df[(test_df["label"] == 1) & (preds == 0)]["text"].tolist()
    missed_by_seed[seed] = missed
    print(f"seed {seed}: recall={m['test_recall']:.2f} "
          f"precision={m['test_precision']:.2f} missed={len(missed)}")

# 5. Summary
results = pd.DataFrame(rows)
print("\n", results.to_string(index=False))
print(f"\nmean recall:    {results['recall'].mean():.2f} +/- {results['recall'].std(ddof=0):.2f}")
print(f"mean precision: {results['precision'].mean():.2f} +/- {results['precision'].std(ddof=0):.2f}")
results.to_csv("v3_results.csv", index=False)

# 6. Attacks missed by every seed (the hardest ones)
always_missed = set(missed_by_seed[SEEDS[0]])
for s in SEEDS[1:]:
    always_missed &= set(missed_by_seed[s])
print(f"\nMissed by all {len(SEEDS)} seeds: {len(always_missed)}")
for text in sorted(always_missed):
    print("  -", text[:120])
