import os
import numpy as np
import pandas as pd
from scipy.stats import binom, norm

SEED = 2026
B_BOOT = 10000
rng = np.random.default_rng(SEED)


def find(*names):
    for n in names:
        if os.path.exists(n):
            return n
    raise FileNotFoundError("Could not find any of: " + ", ".join(names))


def to_bool(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def mid_p(b, c):
    """Two-sided McNemar mid-p value (Fagerland et al., 2013, eqs. 5-6)."""
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    if b == c:
        return 1.0 - 0.5 * binom.pmf(b, n, 0.5)
    return min(1.0, 2 * binom.cdf(m, n, 0.5) - binom.pmf(m, n, 0.5))


def asym_p(b, c):
    n = b + c
    if n == 0:
        return np.nan
    return 2 * norm.sf(abs(b - c) / np.sqrt(n))


def holm(p):
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def boot_ci(d, strata, B):
    """95% bootstrap CI for the mean difference, resampling within each config."""
    n = len(d)
    sums = np.zeros(B)
    for s in np.unique(strata):
        ds = d[strata == s]
        idx = rng.integers(0, len(ds), size=(B, len(ds)))
        sums += ds[idx].sum(axis=1)
    return np.percentile(sums / n, [2.5, 97.5])


def run_test(sub):
    sf_ok = sub["sf_ok"].to_numpy()
    lc_ok = sub["lc0_ok"].to_numpy()
    b = int((~sf_ok & lc_ok).sum())    # only Stockfish wrong
    c = int((sf_ok & ~lc_ok).sum())    # only Leela wrong
    d = sf_ok.astype(float) - lc_ok.astype(float)
    lo, hi = boot_ci(d, sub["config"].to_numpy(), B_BOOT)
    return {
        "n": len(sub),
        "sf_acc": sf_ok.mean(),
        "lc0_acc": lc_ok.mean(),
        "mean_diff": d.mean(),
        "ci_lo": lo,
        "ci_hi": hi,
        "only_sf_wrong": b,
        "only_lc0_wrong": c,
        "both_wrong": int((~sf_ok & ~lc_ok).sum()),
        "discordant": b + c,
        "mid_p": mid_p(b, c),
        "asym_p": asym_p(b, c),
    }


path = find("scored_eval.csv", "results/scored_eval.csv", "data/scored_eval.csv")
df = pd.read_csv(path)
df["sf_ok"] = to_bool(df["sf_eval_ok"])
df["lc0_ok"] = to_bool(df["lc0_eval_ok"])
print("Loaded", len(df), "positions from", path)
print("Settings: seed", SEED, "| bootstrap resamples", B_BOOT)
print("mean_diff = Stockfish accuracy minus Leela accuracy (negative means Leela higher)")
print()

# ---------- family 1: win / draw / loss, then overall ----------
rows = []
for cls in ["win", "draw", "loss"]:
    r = run_test(df[df["tb_class"] == cls])
    r["group"] = cls
    rows.append(r)
class_df = pd.DataFrame(rows)
class_df["mid_p_holm"] = holm(class_df["mid_p"])    # Holm across the 3 classes
overall = run_test(df)
overall["group"] = "overall"
overall["mid_p_holm"] = np.nan                       # single test, no correction
class_df = pd.concat([class_df, pd.DataFrame([overall])], ignore_index=True)
class_df = class_df[["group", "n", "sf_acc", "lc0_acc", "mean_diff", "ci_lo", "ci_hi",
                     "only_sf_wrong", "only_lc0_wrong", "both_wrong",
                     "mid_p", "mid_p_holm", "asym_p"]]

# ---------- family 2: the 110 configurations ----------
rows = []
for config in sorted(df["config"].unique()):
    r = run_test(df[df["config"] == config])
    r["config"] = config
    rows.append(r)
cfg = pd.DataFrame(rows)
cfg["mid_p_holm"] = holm(cfg["mid_p"])    # all 110; configs with no disagreements have p = 1
cfg = cfg[["config", "n", "sf_acc", "lc0_acc", "mean_diff", "ci_lo", "ci_hi",
           "only_sf_wrong", "only_lc0_wrong", "discordant",
           "mid_p", "mid_p_holm", "asym_p"]]
cfg = cfg.sort_values(["mid_p", "discordant"], ascending=[True, False]).reset_index(drop=True)

# ---------- output ----------
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
fmt = lambda x: f"{x:.4g}"

print("=== By true result, plus overall ===")
print(class_df.to_string(index=False, float_format=fmt))
print()
print("=== 110 configurations (sorted by p-value; top 15) ===")
print(cfg.head(15).to_string(index=False, float_format=fmt))
print()
sig = cfg[cfg["mid_p_holm"] < 0.05]
print("Configs with at least one disagreement:", int((cfg["discordant"] > 0).sum()), "of", len(cfg))
print("Configs with raw mid-p < 0.05:         ", int((cfg["mid_p"] < 0.05).sum()))
print("Configs with Holm mid-p < 0.05:        ", len(sig))
print("  of those: Stockfish higher in", int((sig["mean_diff"] > 0).sum()),
      "| Leela higher in", int((sig["mean_diff"] < 0).sum()))

class_df.to_csv("eval_tests_class.csv", index=False)
cfg.to_csv("eval_tests_config.csv", index=False)
print()
print("Saved eval_tests_class.csv and eval_tests_config.csv")
