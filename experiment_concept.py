"""
The Blind Spot: Label-Free Shift Detection Cannot See Concept Shift
and what that costs fairness repair

THE DOCUMENTED GAP
------------------
A survey of supervised fairness under distribution shift (IJCAI 2024) names
changes in P(Y|X) -- CONCEPT SHIFT -- as its hardest case, and reports that it
"often causes the most dramatic real-world fairness failures." Its stated agenda
includes "unsupervised fairness adaptation (where target labels are
unavailable)" and integrating OOD detection with fairness guarantees.

THE STRUCTURAL PROBLEM NOBODY QUANTIFIES
----------------------------------------
Covariate shift moves P(X). That is observable from UNLABELLED target data.
Concept shift moves P(Y|X). That is NOT observable from unlabelled data -- the
features can look identical while the labelling rule underneath has changed.

So any label-free shift detector, including the one in experiment_real.py, has
a STRUCTURAL BLIND SPOT, not a tuning problem. The questions worth answering:

  Q1  How big is the blind spot? Does the detector really stay silent under
      real concept shift while firing on covariate shift?
  Q2  Which shift actually damages post-processing fairness more?
  Q3  If labels are the only way to see concept shift, HOW MANY are needed?
      That converts an impossibility into a budget.

REAL SHIFT, NOT SIMULATED
-------------------------
  SOURCE            : Private-sector workers
  COVARIATE SHIFT   : Private sector, older age band  (P(X) moves)
  CONCEPT SHIFT     : Self-employed workers           (P(Y|X) moves -- income
                      is determined by different factors when you own the
                      business, which is a real structural difference, not a
                      label flip I invented)

Dataset: UCI Adult via sklearn. Runtime ~2 min CPU.
"""

import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(0)
OUT = os.path.dirname(os.path.abspath(__file__))


def load_adult():
    d = fetch_openml("adult", version=2, as_frame=True, parser="auto")
    X = d.data.copy()
    y = (d.target.astype(str).str.contains(">50K")).astype(int).to_numpy()
    A = (X["sex"].astype(str) == "Female").astype(int).to_numpy()
    age = X["age"].astype(float).to_numpy()
    wc = X["workclass"].astype(str).to_numpy()

    feats = X.drop(columns=["sex", "relationship", "workclass"])
    num = feats.select_dtypes(include=[np.number]).fillna(0.0)
    cat = pd.get_dummies(feats.select_dtypes(exclude=[np.number]).astype(str),
                         drop_first=True)
    M = np.hstack([num.to_numpy(float), cat.to_numpy(float)])
    return StandardScaler().fit_transform(M), y, A, age, wc


def dp_gap(pred, A):
    if len(np.unique(A)) < 2:
        return 0.0
    return float(abs(pred[A == 0].mean() - pred[A == 1].mean()))


def accuracy(pred, y):
    return float((pred == y).mean())


def apply_thresholds(sc, A, t):
    return (sc >= np.where(A == 1, t[1], t[0])).astype(int)


def fit_standard(sc, y, A, grid=41, lam=6.0):
    ts = np.linspace(0.05, 0.95, grid)
    best, bv = (0.5, 0.5), -1e9
    for t0 in ts:
        for t1 in ts:
            p = apply_thresholds(sc, A, (t0, t1))
            v = accuracy(p, y) - lam * dp_gap(p, A)
            if v > bv:
                bv, best = v, (t0, t1)
    return best


def asymmetry_stat(src_sc, As, tgt_sc, At):
    """LABEL-FREE: per-group mean score displacement. Sees only P(X)."""
    disp = []
    for a in (0, 1):
        ms, mt = (As == a), (At == a)
        if ms.sum() < 20 or mt.sum() < 20:
            return 0.0
        disp.append(float(tgt_sc[mt].mean() - src_sc[ms].mean()))
    return float(abs(disp[0] - disp[1]))


def calibration_stat_debiased(sc, y, A, n_labels, rng, bins=5, n_perm=12):
    """
    BIAS-CORRECTED calibration drift.

    The raw statistic is |mean(score) - mean(label)| per bin. With few labels
    each bin holds few points, so that absolute difference is inflated by noise
    alone -- which is why the raw estimate FALLS monotonically as labels grow
    (0.0908 -> 0.0414), the signature of small-sample bias rather than signal.

    Correction: a PARAMETRIC BOOTSTRAP null. Simulate labels as
    y ~ Bernoulli(score), which is PERFECTLY CALIBRATED by construction, then
    recompute the statistic at the same label budget. Any value it produces is
    pure sampling noise, so subtracting it debiases the estimate.

    (An earlier version permuted labels within each group instead. That was
    wrong: permutation collapses every bin's label mean to the group mean,
    which is a MAXIMALLY MIS-calibrated reference rather than a null-calibrated
    one. It produced a "floor" larger than the raw statistic -- the giveaway
    that the null was mis-specified, not that the signal was absent.)
    """
    raw = calibration_stat(sc, y, A, n_labels, rng, bins)
    floors = []
    for _ in range(n_perm):
        y_sim = (rng.random(len(sc)) < np.clip(sc, 0, 1)).astype(int)
        floors.append(calibration_stat(sc, y_sim, A, n_labels, rng, bins))
    return float(max(raw - float(np.mean(floors)), 0.0)), raw, float(np.mean(floors))


def calibration_stat(sc, y, A, n_labels, rng, bins=5):
    """
    LABEL-BASED: group-wise calibration error, estimated from n_labels samples.
    Concept shift breaks the score->outcome mapping, so calibration drifts even
    when the score DISTRIBUTION is unchanged. This is the cheapest statistic I
    know of that can see P(Y|X) move.
    """
    if n_labels > len(y):
        n_labels = len(y)
    idx = rng.choice(len(y), n_labels, replace=False)
    s, yy, aa = sc[idx], y[idx], A[idx]
    errs = []
    for a in (0, 1):
        m = aa == a
        if m.sum() < bins * 2:
            continue
        q = np.quantile(s[m], np.linspace(0, 1, bins + 1))
        q[0], q[-1] = -np.inf, np.inf
        for b in range(bins):
            sel = m & (s > q[b]) & (s <= q[b + 1])
            if sel.sum() < 5:
                continue
            errs.append(abs(float(s[sel].mean()) - float(yy[sel].mean())))
    return float(np.mean(errs)) if errs else 0.0


def main():
    print("=" * 78)
    print("The Blind Spot: label-free detection vs CONCEPT shift (UCI Adult)")
    print("=" * 78)

    M, y, A, age, wc = load_adult()
    priv = np.char.startswith(wc.astype(str), "Private")
    selfemp = np.char.startswith(wc.astype(str), "Self-emp")

    src = priv & (age < 40)
    cov = priv & (age >= 45)            # covariate shift: P(X) moves
    con = selfemp & (age < 40)          # concept shift: P(Y|X) moves

    print(f"\n[1/4] Real domains from UCI Adult")
    print(f"      SOURCE  private, age<40     : {int(src.sum()):,}")
    print(f"      COVAR   private, age>=45    : {int(cov.sum()):,}")
    print(f"      CONCEPT self-employed, <40  : {int(con.sum()):,}")

    Xs, ys, As = M[src], y[src], A[src]
    model = LogisticRegression(max_iter=3000).fit(Xs, ys)
    ssc = model.predict_proba(Xs)[:, 1]
    t_std = fit_standard(ssc, ys, As)
    p = apply_thresholds(ssc, As, t_std)
    print(f"      post-processing on source: acc {accuracy(p, ys):.4f}, "
          f"DP gap {dp_gap(p, As):.4f}")

    # verify the two targets really are different KINDS of shift
    print("\n[2/4] Q1 -- is the label-free detector blind to concept shift?")
    # null level from splitting the source in half
    h = np.where(src)[0]
    RNG.shuffle(h)
    a_h, b_h = h[:len(h) // 2], h[len(h) // 2:]
    null = asymmetry_stat(model.predict_proba(M[a_h])[:, 1], A[a_h],
                          model.predict_proba(M[b_h])[:, 1], A[b_h])
    tau = max(3 * null, 0.01)
    print(f"      detector null on source split = {null:.4f}, tau = {tau:.4f}")

    rows = []
    for name, mask in (("covariate", cov), ("concept", con)):
        sc = model.predict_proba(M[mask])[:, 1]
        At, yt = A[mask], y[mask]
        stat = asymmetry_stat(ssc, As, sc, At)
        pred = apply_thresholds(sc, At, t_std)
        # how much did P(Y|X) actually move? measured WITH labels
        cal_src = calibration_stat(ssc, ys, As, len(ys), RNG)
        cal_tgt = calibration_stat(sc, yt, At, len(yt), RNG)
        rows.append({"shift": name, "n": int(mask.sum()),
                     "asymmetry_stat": stat, "fires": bool(stat > tau),
                     "dp_gap": dp_gap(pred, At), "acc": accuracy(pred, yt),
                     "calib_src": cal_src, "calib_tgt": cal_tgt,
                     "calib_drift": cal_tgt - cal_src})
    print("      {:>11} {:>9} {:>8} {:>10} {:>14}".format(
        "shift", "asym", "fires?", "DP gap", "calib drift"))
    for r in rows:
        print("      {:>11} {:>9.4f} {:>8} {:>10.4f} {:>14.4f}".format(
            r["shift"], r["asymmetry_stat"], "YES" if r["fires"] else "no",
            r["dp_gap"], r["calib_drift"]))

    cov_r = [r for r in rows if r["shift"] == "covariate"][0]
    con_r = [r for r in rows if r["shift"] == "concept"][0]
    if cov_r["fires"] and not con_r["fires"]:
        print("      -> BLIND SPOT CONFIRMED: fires on covariate, silent on concept")
    elif not con_r["fires"]:
        print("      -> silent on concept shift (covariate also below tau)")
    else:
        print("      -> detector fired on concept shift too; no clean blind spot")

    print("\n[3/4] Q2 -- which shift damages the fairness repair more?")
    print(f"      covariate shift : DP gap {cov_r['dp_gap']:.4f}  "
          f"(accuracy {cov_r['acc']:.4f})")
    print(f"      concept shift   : DP gap {con_r['dp_gap']:.4f}  "
          f"(accuracy {con_r['acc']:.4f})")
    worse = "concept" if con_r["dp_gap"] > cov_r["dp_gap"] else "covariate"
    print(f"      -> {worse} shift does more fairness damage here")
    if worse == "concept" and not con_r["fires"]:
        print("      -> WORST CASE: the more damaging shift is the invisible one")

    print("\n[4/4] Q3 -- how many labels buy visibility of concept shift?")
    print("      Calibration drift is estimable from a label SAMPLE; the")
    print("      question is how small that sample can be.")
    sc_con = model.predict_proba(M[con])[:, 1]
    y_con, A_con = y[con], A[con]
    budgets = [25, 50, 100, 200, 400, 800]
    src_cal_full = calibration_stat(ssc, ys, As, len(ys), RNG)
    lab_rows = []
    print("      {:>9} {:>9} {:>11} {:>15} {:>10}".format(
        "labels", "raw", "noise floor", "debiased +/-CI", "detected?"))
    for b in budgets:
        trips = [calibration_stat_debiased(sc_con, y_con, A_con, b,
                                           np.random.default_rng(100 + k))
                 for k in range(8)]
        deb = [t[0] for t in trips]
        raw = [t[1] for t in trips]
        flo = [t[2] for t in trips]
        m = float(np.mean(deb))
        ci = float(1.96 * np.std(deb, ddof=1) / np.sqrt(len(deb)))
        detected = (m - ci) > 0.01
        lab_rows.append({"labels": b, "debiased": m, "ci": ci,
                         "raw": float(np.mean(raw)),
                         "noise_floor": float(np.mean(flo)),
                         "detected": bool(detected)})
        print("      {:>9} {:>9.4f} {:>11.4f} {:>9.4f}+/-{:.3f} {:>10}".format(
            b, float(np.mean(raw)), float(np.mean(flo)), m, ci,
            "YES" if detected else "no"))
    first = next((r["labels"] for r in lab_rows if r["detected"]), None)
    if first:
        print(f"      -> concept shift becomes detectable at ~{first} labels")
        print(f"         ({100*first/int(con.sum()):.2f}% of the target domain)")
    else:
        print("      -> not detectable within the budgets tried")

    with open(os.path.join(OUT, "results_concept.json"), "w") as f:
        json.dump({"dataset": "UCI Adult", "tau": tau, "shifts": rows,
                   "label_budget_debiased": lab_rows,
                   "first_detectable_at": first}, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    names = [r["shift"] for r in rows]
    xx = np.arange(len(names))
    ax[0].bar(xx - 0.2, [r["asymmetry_stat"] for r in rows], 0.4,
              label="label-free detector")
    ax[0].bar(xx + 0.2, [r["dp_gap"] for r in rows], 0.4, label="DP gap caused")
    ax[0].axhline(tau, ls="--", c="red", label=f"detector tau={tau:.3f}")
    ax[0].set_xticks(xx)
    ax[0].set_xticklabels(names)
    ax[0].set_title("The blind spot: damage vs visibility")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3, axis="y")

    ax[1].errorbar([r["labels"] for r in lab_rows],
                   [r["debiased"] for r in lab_rows],
                   yerr=[r["ci"] for r in lab_rows], marker="o", capsize=3)
    ax[1].axhline(0.01, ls="--", c="red", label="detection threshold")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("labels drawn from the target domain")
    ax[1].set_ylabel("debiased calibration drift")
    ax[1].set_title("Label cost of seeing concept shift")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "figure_concept.png"), dpi=140)
    print("\nDone. Wrote results_concept.json and figure_concept.png")


if __name__ == "__main__":
    main()
