import os
import pandas as pd


def find(*names):
    for n in names:
        if os.path.exists(n):
            return n
    raise FileNotFoundError("Could not find any of: " + ", ".join(names))


path = find("scored_eval.csv", "results/scored_eval.csv", "data/scored_eval.csv")
df = pd.read_csv(path)
print("Loaded", len(df), "positions from", path)
print()

CLASSES = ["win", "draw", "loss"]
ENGINES = [("Stockfish", "sf_pred", "sf"), ("Leela", "lc0_pred", "lc0")]

true_counts = df["tb_class"].value_counts().reindex(CLASSES)
print("True class counts:", true_counts.to_dict())
print()

summary = []
per_config = pd.DataFrame({"config": sorted(df["config"].unique())}).set_index("config")

for name, col, tag in ENGINES:
    truth = df["tb_class"]
    pred = df[col]

    cm = pd.crosstab(truth, pred).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    print(name, "confusion matrix (rows = truth, columns = prediction)")
    print(cm)
    print("  row sums match true class counts:", bool((cm.sum(axis=1) == true_counts).all()))
    print("  accuracy by true class:",
          {c: round(cm.loc[c, c] / cm.loc[c].sum(), 4) for c in CLASSES})
    print("  overall accuracy:",
          round(sum(cm.loc[c, c] for c in CLASSES) / cm.values.sum(), 4))
    print()

    too_decisive = (truth == "draw") & (pred != "draw")       # draw called a win or loss
    too_drawish = (truth != "draw") & (pred == "draw")        # win or loss called a draw
    swaps = ((truth == "win") & (pred == "loss")) | ((truth == "loss") & (pred == "win"))

    summary.append({
        "engine": name,
        "total_errors": int((truth != pred).sum()),
        "draw_called_win": int(((truth == "draw") & (pred == "win")).sum()),
        "draw_called_loss": int(((truth == "draw") & (pred == "loss")).sum()),
        "too_decisive": int(too_decisive.sum()),
        "win_called_draw": int(((truth == "win") & (pred == "draw")).sum()),
        "loss_called_draw": int(((truth == "loss") & (pred == "draw")).sum()),
        "too_drawish": int(too_drawish.sum()),
        "win_loss_swaps": int(swaps.sum()),
    })

    per_config[tag + "_too_decisive"] = df[too_decisive].groupby("config").size()
    per_config[tag + "_too_drawish"] = df[too_drawish].groupby("config").size()

per_config = per_config.fillna(0).astype(int)

print("=== Error summary ===")
print(pd.DataFrame(summary).set_index("engine").T.to_string())
print()

for tag, name in [("sf", "Stockfish"), ("lc0", "Leela")]:
    for kind in ["too_decisive", "too_drawish"]:
        s = per_config[tag + "_" + kind].sort_values(ascending=False)
        total = int(s.sum())
        print("=== %s: %s (%d errors) ===" % (name, kind, total))
        if total == 0:
            print("none")
            print()
            continue
        print("configs with at least one:", int((s > 0).sum()), "of", len(s))
        print("share of these errors in the top 5 configs: %.1f%%"
              % (100 * s.head(5).sum() / total))
        print(s.head(10).to_string())
        print()

per_config.to_csv("confusion_by_config.csv")
print("Saved confusion_by_config.csv")
