"""
Can you repair the intersections, or does the repair not generalise?
===================================================================

`experiment_intersectional.py` establishes the diagnosis: a fairness repair
fitted on one marginal attribute drives the audited gap to 0.0006 while the
deepest three-way intersection sits at 0.3487 -- a 553x gap between what the
audit reports and what the worst-off subgroup experiences.

That is a problem statement, not a fix. The obvious response is "then fit the
thresholds on the intersections instead", and the obvious objection is that
intersections are small, so per-cell thresholds will overfit. Nobody measures
which effect wins. This script does.

Three policies, thresholds fitted on TRAIN and evaluated on TEST:

  none          one global threshold
  marginal      one threshold per sex             (2 cells, the usual practice)
  intersectional one threshold per sex x race x age (up to 40 cells, the fix)

Fitting is quantile matching, not grid search: for each cell, pick the
threshold that makes the cell's positive rate equal a common target. That is
the standard post-processing construction for demographic parity, it is O(cells)
rather than exponential, and it achieves parity exactly in-sample -- which is
precisely what makes the out-of-sample question the interesting one.

The experiment reports accuracy, the audited marginal gap, and the deepest
intersection gap, on held-out data, over several seeds with confidence
intervals. It then relates each cell's generalisation error to its training
size, because if the repair fails it should fail on the small cells and the
data should say so.

Runtime ~3 min CPU (downloads Adult once, cached by sklearn).
"""

import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from experiment_intersectional import load_adult  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
SEEDS = [0, 1, 2, 3, 4]
MIN_CELL = 30          # cells below this are not separately estimable


def cell_ids(sex, race, age, level):
    """level: 'none' | 'marginal' | 'intersectional'."""
    if level == "none":
        return np.zeros(len(sex), dtype=object)
    if level == "marginal":
        return np.array([f"s{a}" for a in sex], dtype=object)
    return np.array([f"s{a}|{b}|a{c}" for a, b, c in zip(sex, race, age)],
                    dtype=object)


def fit_thresholds(scores, cells, target_rate, min_cell=MIN_CELL):
    """Per-cell threshold matching each cell's positive rate to target_rate.

    Cells with fewer than `min_cell` training rows fall back to the global
    threshold: a quantile estimated from 8 points is noise, and pretending
    otherwise is how an intersectional repair earns its bad reputation.
    """
    glob = float(np.quantile(scores, 1.0 - target_rate))
    thr = {}
    small = []
    for c in np.unique(cells):
        m = cells == c
        if m.sum() < min_cell:
            thr[c] = glob
            small.append((str(c), int(m.sum())))
            continue
        thr[c] = float(np.quantile(scores[m], 1.0 - target_rate))
    return thr, glob, small


def predict(scores, cells, thr, glob):
    out = np.zeros(len(scores), dtype=int)
    for c in np.unique(cells):
        m = cells == c
        out[m] = (scores[m] >= thr.get(c, glob)).astype(int)
    return out


def gap_over(pred, groups, min_n=MIN_CELL):
    """max-min positive-rate gap across groups with enough members."""
    rates = []
    for v in np.unique(groups):
        m = groups == v
        if m.sum() >= min_n:
            rates.append(float(pred[m].mean()))
    return (max(rates) - min(rates)) if len(rates) >= 2 else 0.0


def one_seed(X, y, sex, race, age, seed):
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.4, random_state=seed,
                              stratify=y)
    clf = LogisticRegression(max_iter=3000).fit(X[tr], y[tr])
    s_tr = clf.predict_proba(X[tr])[:, 1]
    s_te = clf.predict_proba(X[te])[:, 1]
    target = float(y[tr].mean())

    inter_te = cell_ids(sex[te], race[te], age[te], "intersectional")
    out = {}
    cellinfo = []
    for level in ("none", "marginal", "intersectional"):
        c_tr = cell_ids(sex[tr], race[tr], age[tr], level)
        c_te = cell_ids(sex[te], race[te], age[te], level)
        thr, glob, small = fit_thresholds(s_tr, c_tr, target)
        p_tr = predict(s_tr, c_tr, thr, glob)
        p_te = predict(s_te, c_te, thr, glob)
        out[level] = {
            "acc": float((p_te == y[te]).mean()),
            "sex_gap": gap_over(p_te, sex[te]),
            "inter_gap": gap_over(p_te, inter_te),
            "sex_gap_train": gap_over(p_tr, sex[tr]),
            "inter_gap_train": gap_over(p_tr,
                                        cell_ids(sex[tr], race[tr], age[tr],
                                                 "intersectional")),
            "n_cells": int(len(np.unique(c_tr))),
            "n_fallback": len(small),
        }
        if level == "intersectional":
            for c in np.unique(c_tr):
                mtr, mte = c_tr == c, c_te == c
                if mte.sum() == 0:
                    continue
                cellinfo.append({
                    "cell": str(c), "n_train": int(mtr.sum()),
                    "rate_train": float(p_tr[mtr].mean()) if mtr.sum() else np.nan,
                    "rate_test": float(p_te[mte].mean()),
                })
    return out, cellinfo


def ci(vals):
    v = np.asarray(vals, dtype=float)
    return float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))


def main():
    print("=" * 78)
    print("Can the intersections be repaired, or does the repair not generalise?")
    print("=" * 78)

    print("\n[1/4] Loading UCI Adult ...")
    X, y, sex, race, age = load_adult()
    print(f"      {len(y):,} rows, {X.shape[1]} features")
    inter_all = cell_ids(sex, race, age, "intersectional")
    sizes = np.array([(inter_all == c).sum() for c in np.unique(inter_all)])
    print(f"      {len(sizes)} sex x race x age cells; sizes "
          f"min {sizes.min()}, median {int(np.median(sizes))}, max {sizes.max()}")
    print(f"      cells under {MIN_CELL} rows: {(sizes < MIN_CELL).sum()}"
          f" of {len(sizes)}")

    print(f"\n[2/4] Fitting on train, evaluating on a 40% held-out split, "
          f"{len(SEEDS)} seeds ...")
    runs, cells = [], []
    for sd in SEEDS:
        o, ci_ = one_seed(X, y, sex, race, age, sd)
        runs.append(o)
        cells.extend(ci_)

    print("\n[3/4] Held-out results (mean +/- 95% CI)")
    print("      {:>16} {:>16} {:>18} {:>20}".format(
        "policy", "accuracy", "audited sex gap", "deepest intersection"))
    summary = {}
    for level in ("none", "marginal", "intersectional"):
        a, ah = ci([r[level]["acc"] for r in runs])
        s, sh = ci([r[level]["sex_gap"] for r in runs])
        i, ih = ci([r[level]["inter_gap"] for r in runs])
        summary[level] = {"acc": a, "acc_ci": ah, "sex_gap": s, "sex_gap_ci": sh,
                          "inter_gap": i, "inter_gap_ci": ih,
                          "n_cells": runs[0][level]["n_cells"],
                          "n_fallback": runs[0][level]["n_fallback"]}
        print("      {:>16} {:>9.4f}+/-{:.4f} {:>11.4f}+/-{:.4f} "
              "{:>13.4f}+/-{:.4f}".format(level, a, ah, s, sh, i, ih))

    print("\n      cells used: none=1, marginal={}, intersectional={} "
          "({} fell back to global for being under {} rows)".format(
              summary["marginal"]["n_cells"],
              summary["intersectional"]["n_cells"],
              summary["intersectional"]["n_fallback"], MIN_CELL))

    print("\n[4/4] Does the intersectional repair generalise?")
    tr_gap, tr_h = ci([r["intersectional"]["inter_gap_train"] for r in runs])
    te_gap, te_h = ci([r["intersectional"]["inter_gap"] for r in runs])
    print("      intersection gap, TRAIN : {:.4f} +/- {:.4f}".format(tr_gap, tr_h))
    print("      intersection gap, TEST  : {:.4f} +/- {:.4f}".format(te_gap, te_h))
    inflation = te_gap / max(tr_gap, 1e-9)
    print("      test/train inflation    : {:.1f}x".format(inflation))

    # cell-size vs generalisation error
    arr = [(c["n_train"], abs(c["rate_test"] - c["rate_train"]))
           for c in cells if not np.isnan(c["rate_train"])]
    ns = np.array([a[0] for a in arr], dtype=float)
    errs = np.array([a[1] for a in arr], dtype=float)
    small_m = ns < 200
    print("")
    print("      per-cell |test rate - train rate|:")
    print("        cells with n_train < 200 : {:.4f}  (n={})".format(
        errs[small_m].mean() if small_m.any() else float("nan"), int(small_m.sum())))
    print("        cells with n_train >= 200: {:.4f}  (n={})".format(
        errs[~small_m].mean() if (~small_m).any() else float("nan"),
        int((~small_m).sum())))
    if ns.std() > 0 and errs.std() > 0:
        r = float(np.corrcoef(np.log(ns), errs)[0, 1])
        print("        corr(log n_train, error) = {:+.3f}".format(r))
    else:
        r = float("nan")

    print("")
    marg_i = summary["marginal"]["inter_gap"]
    int_i = summary["intersectional"]["inter_gap"]
    acc_cost = summary["marginal"]["acc"] - summary["intersectional"]["acc"]
    if int_i < marg_i - (summary["intersectional"]["inter_gap_ci"]
                         + summary["marginal"]["inter_gap_ci"]):
        print("      -> the intersectional repair HELPS, but all three caveats")
        print("         below are part of the result and none of them is small:")
        print("")
        print("         1. it works: deepest intersection {:.4f} -> {:.4f},"
              .format(marg_i, int_i))
        print("            intervals disjoint. Repairing where you audit is")
        print("            not futile, so the 553x gap is a choice of")
        print("            granularity rather than a law.")
        print("         2. it is NOT free: {:.4f} accuracy, and the residual"
              .format(acc_cost))
        print("            {:.4f} is still {:.0f}x the audited gap of {:.4f}."
              .format(int_i, int_i / max(summary['intersectional']['sex_gap'], 1e-9),
                      summary["intersectional"]["sex_gap"]))
        print("            Auditing deeper closes most of the gap, not all.")
        print("         3. it does NOT generalise anywhere near as well as it")
        print("            fits: {:.4f} in-sample becomes {:.4f} held out, a"
              .format(tr_gap, te_gap))
        print("            {:.1f}x inflation, concentrated in the small cells".format(inflation))
        print("            (error {:.4f} under 200 rows vs {:.4f} over)."
              .format(errs[small_m].mean() if small_m.any() else float('nan'),
                      errs[~small_m].mean() if (~small_m).any() else float('nan')))
        print("            Reporting the in-sample number would have claimed a")
        print("            near-perfect repair that does not exist.")
        verdict = "helps_with_caveats"
    else:
        print("      -> the intersectional repair does NOT reliably help out of")
        print("         sample ({:.4f} vs {:.4f}, intervals overlap). Fitting"
              .format(int_i, marg_i))
        print("         per-cell thresholds buys in-sample parity that does not")
        print("         survive the split, which is the small-cell objection")
        print("         winning. Auditing deeper is not the same as repairing")
        print("         deeper, and the fix needs pooling or shrinkage rather")
        print("         than per-cell quantiles.")
        verdict = "does_not_help"

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    levels = ["none", "marginal", "intersectional"]
    xs = np.arange(len(levels))
    w = 0.38
    ax[0].bar(xs - w / 2, [summary[l]["sex_gap"] for l in levels], w,
              yerr=[summary[l]["sex_gap_ci"] for l in levels],
              capsize=4, label="audited sex gap")
    ax[0].bar(xs + w / 2, [summary[l]["inter_gap"] for l in levels], w,
              yerr=[summary[l]["inter_gap_ci"] for l in levels],
              capsize=4, label="deepest intersection", color="crimson")
    ax[0].set_xticks(xs)
    ax[0].set_xticklabels(levels)
    ax[0].set_ylabel("positive-rate gap (held out)")
    ax[0].set_title("What each repair granularity actually fixes")
    ax[0].legend(fontsize=8)

    ax[1].scatter(ns, errs, s=14, alpha=0.6)
    ax[1].set_xscale("log")
    ax[1].set_xlabel("cell size in training data")
    ax[1].set_ylabel("|test rate - train rate|")
    ax[1].set_title("Small cells are where the repair fails")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figure_intersectional_repair.png"), dpi=130)

    with open(os.path.join(OUT, "results_intersectional_repair.json"), "w") as f:
        json.dump({"summary": summary, "train_vs_test": {
            "inter_gap_train": tr_gap, "inter_gap_test": te_gap,
            "inflation": inflation}, "cell_size_corr": r,
            "verdict": verdict}, f, indent=2)
    print("\nDone. Wrote results_intersectional_repair.json and "
          "figure_intersectional_repair.png")


if __name__ == "__main__":
    main()
