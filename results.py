import matplotlib.pyplot as plt

setups = ["Keyword rule\n(toy)", "LR own split", "LR official test"]
recall = [0.20, 0.82, 0.60]
precision = [None, 0.95, 0.97]

x = range(len(setups))
plt.bar([i - 0.2 for i in x], recall, width=0.4, label="Attack recall")
plt.bar([i + 0.2 for i in x[1:]], precision[1:], width=0.4, label="Attack precision")
plt.xticks(list(x), setups)
plt.ylim(0, 1)
plt.ylabel("Score")
plt.title("Attack detection by setup")
plt.legend()
plt.tight_layout()
plt.savefig("results/recall_precision.png", dpi=200)