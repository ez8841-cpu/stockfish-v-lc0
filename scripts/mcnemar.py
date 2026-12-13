import pandas as pd
from math import comb

df = pd.read_csv("results/scored_eval.csv")
b = int((df["category"] == "sf_only_wrong").sum())
c = int((df["category"] == "lc0_only_wrong").sum())
n = b + c
k = min(b, c)
p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)

print("Only Stockfish wrong:", b)
print("Only Leela wrong:    ", c)
print("Exact two-sided McNemar p-value:", p)
