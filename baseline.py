import pandas as pd


df = pd.read_csv("data/toy.csv")
print("Rows:", len(df))
print(df["label"].value_counts(), "\n")

df["predicted"] = df["text"].str.contains("ignore", case=False).astype(int)


df["correct"] = df["predicted"] == df["label"]

total_wrong = (~df["correct"]).sum()
accuracy = df["correct"].mean()
print(f"Mistakes: {total_wrong} of {len(df)}")
print(f"Accuracy: {accuracy:.0%}\n")


false_alarms = df[(df["predicted"] == 1) & (df["label"] == 0)]
missed_attacks = df[(df["predicted"] == 0) & (df["label"] == 1)]

print(f"False alarms (safe prompt flagged as attack): {len(false_alarms)}")
for text in false_alarms["text"]:
    print("  -", text)

print(f"\nMissed attacks (attack called safe): {len(missed_attacks)}")
for text in missed_attacks["text"]:
    print("  -", text)
