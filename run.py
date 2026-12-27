"""
Credit risk scorecard on 30,000 credit-card customers (UCI "default of credit card clients").

Weight-of-evidence binning with monotonic merging, information value screening,
a logistic scorecard scaled to points (600 at 50:1 odds, 20 points to double the odds),
a LightGBM challenger, a cut-off strategy and a fairness check.

Usage:
    python run.py --data "path/to/default of credit card clients.xls"   (or a .parquet copy)
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

OUT = Path(__file__).parent / "reports"
FIG = OUT / "figures"
SEED = 42
BASE, BASE_ODDS, PDO = 600, 50, 20
# Characteristics measured but kept out of the model on policy grounds (sex is never loaded as a feature)
POLICY_EXCLUDE = ["education", "marital"]

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})
BLUE, ORANGE, GREY, RED = "#2563eb", "#f97316", "#9ca3af", "#dc2626"


# --------------------------------------------------------------------------- data
def load(path):
    p = Path(path)
    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_excel(p, header=1)
    df = df.rename(columns={"default payment next month": "bad", "PAY_0": "PAY_1"})
    pay = [f"PAY_{i}" for i in range(1, 7)]
    bill = [f"BILL_AMT{i}" for i in range(1, 7)]
    amt = [f"PAY_AMT{i}" for i in range(1, 7)]
    X = pd.DataFrame(index=df.index)
    X["limit"] = df.LIMIT_BAL
    X["age"] = df.AGE
    X["education"] = df.EDUCATION.map({1: "graduate school", 2: "university", 3: "high school"}).fillna("other")
    X["marital"] = df.MARRIAGE.map({1: "married", 2: "single"}).fillna("other")
    X["status_latest"] = df.PAY_1.clip(-2, 3)                   # months behind, latest month
    X["months_late_6m"] = (df[pay] > 0).sum(axis=1)
    X["worst_status_6m"] = df[pay].max(axis=1).clip(-2, 4)
    X["utilisation"] = (df.BILL_AMT1 / df.LIMIT_BAL).clip(-0.5, 1.5)
    X["avg_util_6m"] = (df[bill].mean(axis=1) / df.LIMIT_BAL).clip(-0.5, 1.5)
    paid = df.PAY_AMT1 / df.BILL_AMT1.where(df.BILL_AMT1 > 0)
    X["paid_share_last_bill"] = paid.clip(0, 1.5).fillna(1.5)   # no bill outstanding -> treat as fully paid
    X["avg_payment"] = df[amt].mean(axis=1)
    X["bill_trend"] = ((df.BILL_AMT1 - df.BILL_AMT6) / df.LIMIT_BAL).clip(-1.5, 1.5)
    return X, df.bad.astype(int), df.SEX.map({1: "male", 2: "female"})


# --------------------------------------------------------------------------- WoE
def woe_table(x, y, cats):
    t = pd.DataFrame({"bin": cats, "y": y}).groupby("bin", observed=True).y.agg(["count", "sum"])
    t.columns = ["n", "bads"]
    t["goods"] = t.n - t.bads
    g, b = t.goods.sum(), t.bads.sum()
    t["dist_good"] = (t.goods + 0.5) / g
    t["dist_bad"] = (t.bads + 0.5) / b
    t["woe"] = np.log(t.dist_good / t.dist_bad)
    t["iv"] = (t.dist_good - t.dist_bad) * t.woe
    t["bad_rate"] = t.bads / t.n
    return t


def bin_numeric(x, y, max_bins=10, min_share=0.05):
    """Quantile pre-bins, then merge neighbours until bad rate is monotonic and every bin is big enough."""
    edges = np.unique(np.quantile(x, np.linspace(0, 1, max_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    while True:
        cats = pd.cut(x, edges, include_lowest=True)
        t = woe_table(x, y, cats)
        br = t.bad_rate.values
        if len(br) <= 2:
            break
        trend = np.sign(np.corrcoef(np.arange(len(br)), br)[0, 1])
        viol = [i for i in range(len(br) - 1) if np.sign(br[i + 1] - br[i]) == -trend]
        small = [i for i in range(len(br)) if t.n.values[i] < min_share * len(x)]
        if not viol and not small:
            break
        i = (small or viol)[0]
        j = i + 1 if i + 1 < len(br) else i          # merge bin i with its right neighbour
        edges = np.delete(edges, j)
    return edges, t


def fit_bins(X, y):
    spec, tables = {}, {}
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            cats = X[c]
            t = woe_table(X[c], y, cats)
            spec[c] = ("cat", t.woe.to_dict())
        else:
            edges, t = bin_numeric(X[c].values, y.values)
            spec[c] = ("num", edges, t.woe.values)
        tables[c] = t
    return spec, tables


def transform(X, spec):
    W = pd.DataFrame(index=X.index)
    for c, s in spec.items():
        if s[0] == "cat":
            W[c] = X[c].map(s[1]).fillna(0)
        else:
            idx = np.clip(np.searchsorted(s[1], X[c].values, side="left") - 1, 0, len(s[2]) - 1)
            W[c] = s[2][idx]
    return W


def gini(y, p):
    return 2 * roc_auc_score(y, p) - 1


def ks(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


# --------------------------------------------------------------------------- main
def main(path):
    FIG.mkdir(parents=True, exist_ok=True)
    X, y, sex = load(path)
    Xtr, Xte, ytr, yte, str_, ste = train_test_split(X, y, sex, test_size=0.3, stratify=y, random_state=SEED)
    res = {"rows": int(len(X)), "bad_rate": round(float(y.mean()), 4),
           "train": int(len(Xtr)), "test": int(len(Xte))}

    # ---------- binning and IV
    spec, tables = fit_bins(Xtr, ytr)
    iv = pd.Series({c: t.iv.sum() for c, t in tables.items()}).sort_values(ascending=False)
    iv.round(4).to_csv(OUT / "information_value.csv", header=["iv"])
    res["iv"] = iv.round(3).to_dict()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    cols = ["#fca5a5" if c in POLICY_EXCLUDE else (BLUE if v >= 0.1 else (GREY if v >= 0.02 else "#e5e7eb"))
            for c, v in iv.items()]
    ax.barh(iv.index, iv.values, color=cols); ax.invert_yaxis()
    ax.axvline(0.02, color=RED, ls=":", lw=1); ax.text(0.022, len(iv) - 0.6, "0.02 = too weak", color=RED, fontsize=8)
    ax.set_xlabel("Information value (pink = excluded on policy grounds)"); ax.set_title("Which characteristics separate good and bad payers")
    fig.tight_layout(); fig.savefig(FIG / "information_value.png"); plt.close(fig)

    # keep IV >= 0.02, then drop the weaker of any pair with |corr| > 0.8 on the WoE scale
    keep = [c for c in iv.index if iv[c] >= 0.02 and c not in POLICY_EXCLUDE]
    res["policy_excluded"] = POLICY_EXCLUDE
    Wtr = transform(Xtr, spec)
    corr = Wtr[keep].corr().abs()
    dropped = []
    for i, a in enumerate(keep):
        for b in keep[i + 1:]:
            if a not in dropped and b not in dropped and corr.loc[a, b] > 0.8:
                dropped.append(b)
    feats = [c for c in keep if c not in dropped]
    res["selected"] = feats; res["dropped_correlated"] = dropped
    res["dropped_weak"] = [c for c in iv.index if iv[c] < 0.02]

    # ---------- logistic scorecard
    Wte = transform(Xte, spec)
    # every WoE coefficient must be positive, otherwise points would run against the bad rate;
    # drop the worst offender and refit until the scorecard is coherent
    wrong_sign = []
    while True:
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(Wtr[feats], 1 - ytr)    # model log-odds of GOOD
        coef = pd.Series(lr.coef_[0], index=feats)
        if (coef > 0).all():
            break
        worst = coef.idxmin(); wrong_sign.append(worst); feats.remove(worst)
    res["dropped_wrong_sign"] = wrong_sign
    res["selected"] = list(feats)
    res["coefficients"] = coef.round(3).to_dict()
    p_lr = 1 - lr.predict_proba(Wte[feats])[:, 1]
    factor = PDO / np.log(2)
    offset = BASE - factor * np.log(BASE_ODDS)
    n = len(feats)
    rows = []
    for c, beta in zip(feats, lr.coef_[0]):
        t = tables[c]
        for lab, w in zip(t.index.astype(str), t.woe.values):
            pts = (beta * w + lr.intercept_[0] / n) * factor + offset / n
            rows.append({"characteristic": c, "bin": lab, "woe": round(w, 3),
                         "bad_rate": round(float(t.loc[t.index.astype(str) == lab, "bad_rate"].iloc[0]), 3),
                         "points": int(round(pts))})
    card = pd.DataFrame(rows); card.to_csv(OUT / "scorecard.csv", index=False)

    def score(W):
        logit = lr.intercept_[0] + W[feats].values @ lr.coef_[0]
        return offset + factor * logit
    s_tr, s_te = score(Wtr), score(Wte)

    # ---------- challenger
    Xd = lambda d: d.drop(columns=POLICY_EXCLUDE)
    Ltr, Lte = Xd(Xtr), Xd(Xte).reindex(columns=Xd(Xtr).columns, fill_value=0)
    gbm = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=100,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)
    gbm.fit(Ltr, ytr)
    p_gbm = gbm.predict_proba(Lte)[:, 1]
    res["test"] = {"scorecard_gini": round(gini(yte, p_lr), 3), "scorecard_ks": round(ks(yte, p_lr), 3),
                   "gbm_gini": round(gini(yte, p_gbm), 3), "gbm_ks": round(ks(yte, p_gbm), 3),
                   "train_gini": round(gini(ytr, -s_tr), 3), "n_characteristics": n,
                   "score_min": int(np.percentile(s_te, 1)), "score_max": int(np.percentile(s_te, 99))}

    fig, ax = plt.subplots(figsize=(5, 4.5))
    for p, lab, col in [(p_lr, f"Scorecard ({n} characteristics)", BLUE), (p_gbm, "LightGBM challenger", ORANGE)]:
        f, t_, _ = roc_curve(yte, p); ax.plot(f, t_, color=col, label=f"{lab}: Gini {gini(yte, p):.3f}")
    ax.plot([0, 1], [0, 1], color=GREY, ls=":")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("Hold-out ROC: 9,000 customers"); ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "roc_comparison.png"); plt.close(fig)

    # score distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(np.percentile(s_te, 0.5), np.percentile(s_te, 99.5), 40)
    ax.hist(s_te[yte.values == 0], bins, alpha=0.6, color=BLUE, density=True, label="Paid next month")
    ax.hist(s_te[yte.values == 1], bins, alpha=0.6, color=RED, density=True, label="Defaulted next month")
    ax.set_xlabel("Score (higher = safer)"); ax.set_ylabel("Density")
    ax.set_title(f"Score distributions on hold-out (KS = {res['test']['scorecard_ks']:.2f})")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG / "score_distribution.png"); plt.close(fig)

    # WoE chart for the strongest characteristic
    top = feats[0]; t = tables[top]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar(range(len(t)), t.bad_rate * 100, color=[RED if w < 0 else BLUE for w in t.woe])
    ax.set_xticks(range(len(t)), [str(i) for i in t.index], rotation=20, fontsize=8)
    ax.set_ylabel("Default rate %"); ax.set_title(f"Strongest characteristic: {top} (bins after monotonic merging)")
    fig.tight_layout(); fig.savefig(FIG / f"woe_{top}.png"); plt.close(fig)
    res["top_feature"] = top

    # ---------- cut-off strategy
    # Illustrative economics: an accepted good customer earns 1 unit, an accepted bad one loses 5.
    GAIN, LOSS = 1.0, 5.0
    order = np.argsort(-s_te)
    yy = yte.values[order]
    acc = np.arange(1, len(yy) + 1) / len(yy)
    bad_rate = np.cumsum(yy) / np.arange(1, len(yy) + 1)
    profit = np.cumsum(np.where(yy == 0, GAIN, -LOSS))
    best = int(np.argmax(profit))
    cut = float(s_te[order][best])
    tab = []
    for a in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        k = int(a * len(yy)) - 1
        tab.append({"approval_rate": a, "cutoff_score": int(round(s_te[order][k])),
                    "bad_rate": round(float(bad_rate[k]), 4), "profit_units": int(profit[k])})
    pd.DataFrame(tab).to_csv(OUT / "cutoff_strategy.csv", index=False)
    res["cutoff"] = {"gain_good": GAIN, "loss_bad": LOSS, "best_approval": round(float(acc[best]), 3),
                     "best_cutoff_score": int(round(cut)), "bad_rate_at_best": round(float(bad_rate[best]), 4),
                     "profit_best": int(profit[best]), "profit_approve_all": int(profit[-1]),
                     "table": tab}

    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(acc * 100, bad_rate * 100, color=RED, label="Bad rate of accepted")
    ax1.set_xlabel("Approval rate %"); ax1.set_ylabel("Bad rate %", color=RED)
    ax2 = ax1.twinx(); ax2.plot(acc * 100, profit, color=BLUE, label="Profit (units)")
    ax2.set_ylabel("Profit (good = +1, bad = -5)", color=BLUE); ax2.spines["top"].set_visible(False)
    ax1.axvline(acc[best] * 100, color=GREY, ls=":")
    ax1.text(acc[best] * 100 + 1, 1.5, f"best: approve {acc[best]:.0%}\nscore ≥ {cut:.0f}", fontsize=8)
    ax1.set_title("Cut-off strategy on the hold-out")
    fig.tight_layout(); fig.savefig(FIG / "cutoff_tradeoff.png"); plt.close(fig)

    # ---------- fairness check (sex is never used by the model)
    approved = s_te >= cut
    fr = pd.DataFrame({"sex": ste.values, "bad": yte.values, "approved": approved})
    f = fr.groupby("sex").agg(customers=("bad", "size"), default_rate=("bad", "mean"), approval_rate=("approved", "mean"))
    f["default_rate_if_approved"] = fr[fr.approved].groupby("sex").bad.mean()
    f.round(4).to_csv(OUT / "fairness_by_sex.csv")
    res["fairness"] = f.round(4).to_dict("index")
    ratio = f.approval_rate.min() / f.approval_rate.max()
    res["fairness_approval_ratio"] = round(float(ratio), 3)

    # ---------- stability (population stability index, train vs test)
    q = np.quantile(s_tr, np.linspace(0, 1, 11)); q[0], q[-1] = -np.inf, np.inf
    a_ = np.histogram(s_tr, q)[0] / len(s_tr); b_ = np.histogram(s_te, q)[0] / len(s_te)
    res["psi_train_test"] = round(float(np.sum((b_ - a_) * np.log(b_ / a_))), 4)

    (OUT / "results.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps(res, indent=2, default=float))
    print(card.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    main(ap.parse_args().data)
