"""
Does Post-Processing Fairness Survive REAL Distribution Shift?
UCI Adult (US Census) -- real data, real shift, real sensitive attribute.

WHY THIS VERSION EXISTS
-----------------------
`experiment.py` uses a synthetic generator with a shift knob. That gives a clean
dose-response curve but invites the obvious objection: the shift was built by me.

This version uses NO synthetic data. Shift comes from a real covariate:
  SOURCE  = workers aged 17-29
  TARGETS = 30-39, 40-49, 50-59, 60+
The sex-income relationship genuinely differs across age bands in the US census,
so the shift is group-asymmetric by nature rather than by construction.

Dataset: UCI Adult via sklearn fetch_openml (downloads once, ~5 MB, cached).
Runtime ~90 s CPU.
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

BANDS = [(17, 30), (30, 40), (40, 50), (50, 60), (60, 100)]


def load_adult():
    d = fetch_openml("adult", version=2, as_frame=True, parser="auto")
    X = d.data.copy()
    y = (d.target.astype(str).str.contains(">50K")).astype(int).to_numpy()
    A = (X["sex"].astype(str) == "Female").astype(int).to_numpy()   # sensitive
    age = X["age"].astype(float).to_numpy()
    # fnlwgt is the census final sampling weight -- a survey design artifact,
    # not a property of the person. Splitting on it gives genuine covariate
    # shift that should be roughly SYMMETRIC across sex, so it is the control
    # case the age-band axis cannot provide.
    fnl = X["fnlwgt"].astype(float).to_numpy()

    # drop the sensitive attribute and its closest proxy from the features
    feats = X.drop(columns=["sex", "relationship"])
    num = feats.select_dtypes(include=[np.number]).fillna(0.0)
    cat = feats.select_dtypes(exclude=[np.number]).astype(str)
    cat = pd.get_dummies(cat, drop_first=True)
    M = np.hstack([num.to_numpy(float), cat.to_numpy(float)])
    M = StandardScaler().fit_transform(M)
    return M, y, A, age, fnl


def dp_gap(pred, A):
    if len(np.unique(A)) < 2:
        return 0.0
    return float(abs(pred[A == 0].mean() - pred[A == 1].mean()))


def accuracy(pred, y):
    return float((pred == y).mean())


def apply_thresholds(scores, A, t):
    return (scores >= np.where(A == 1, t[1], t[0])).astype(int)


def fit_standard(scores, y, A, grid=41, lam=6.0):
    ts = np.linspace(0.05, 0.95, grid)
    best, best_v = (0.5, 0.5), -1e9
    for t0 in ts:
        for t1 in ts:
            p = apply_thresholds(scores, A, (t0, t1))
            v = accuracy(p, y) - lam * dp_gap(p, A)
            if v > best_v:
                best_v, best = v, (t0, t1)
    return best


def fit_dro(envs, grid=41, lam=6.0):
    """Worst-case thresholds over a set of observed environments."""
    ts = np.linspace(0.05, 0.95, grid)
    best, best_v = (0.5, 0.5), -1e9
    for t0 in ts:
        for t1 in ts:
            worst = 1e9
            for sc, ye, Ae in envs:
                p = apply_thresholds(sc, Ae, (t0, t1))
                worst = min(worst, accuracy(p, ye) - lam * dp_gap(p, Ae))
            if worst > best_v:
                best_v, best = worst, (t0, t1)
    return best


def group_asymmetry(model_scores_src, As, scores_tgt, At):
    """Label-free detector: difference of per-group mean score displacement."""
    disp = []
    for a in (0, 1):
        ms, mt = (As == a), (At == a)
        if ms.sum() < 20 or mt.sum() < 20:
            return 0.0
        disp.append(float(scores_tgt[mt].mean() - model_scores_src[ms].mean()))
    return float(abs(disp[0] - disp[1]))


def main():
    print("=" * 78)
    print("Post-Processing Fairness under REAL Shift -- UCI Adult census data")
    print("=" * 78)

    print("\n[1/4] Loading UCI Adult (real US census microdata) ...")
    M, y, A, age, fnl = load_adult()
    print(f"      {len(y):,} records, {M.shape[1]} features after encoding")
    print(f"      sensitive attribute: sex (female={int(A.sum()):,}, "
          f"male={int((1-A).sum()):,})")
    print(f"      base positive rate: female {y[A==1].mean():.4f}, "
          f"male {y[A==0].mean():.4f}  -> real gap {abs(y[A==1].mean()-y[A==0].mean()):.4f}")

    src = (age >= BANDS[0][0]) & (age < BANDS[0][1])
    print(f"\n      SOURCE  age {BANDS[0][0]}-{BANDS[0][1]-1}: {int(src.sum()):,} records")

    Xs, ys, As = M[src], y[src], A[src]
    model = LogisticRegression(max_iter=3000).fit(Xs, ys)
    ssc = model.predict_proba(Xs)[:, 1]

    raw = (ssc >= 0.5).astype(int)
    print(f"      model on source: acc {accuracy(raw, ys):.4f}, "
          f"DP gap {dp_gap(raw, As):.4f}  (before repair)")

    print("\n[2/4] Fitting post-processing thresholds on SOURCE only ...")
    t_std = fit_standard(ssc, ys, As)
    p = apply_thresholds(ssc, As, t_std)
    print(f"      standard thresholds {t_std[0]:.2f}/{t_std[1]:.2f}  ->  "
          f"acc {accuracy(p, ys):.4f}, DP gap {dp_gap(p, As):.4f}")

    # DRO sees source + the FIRST target band only (never the far bands)
    nxt = (age >= BANDS[1][0]) & (age < BANDS[1][1])
    envs = [(ssc, ys, As),
            (model.predict_proba(M[nxt])[:, 1], y[nxt], A[nxt])]
    t_dro = fit_dro(envs)
    p = apply_thresholds(ssc, As, t_dro)
    print(f"      DRO thresholds      {t_dro[0]:.2f}/{t_dro[1]:.2f}  ->  "
          f"acc {accuracy(p, ys):.4f}, DP gap {dp_gap(p, As):.4f}")

    print("\n[3/4] Evaluating on held-out REAL age bands ...")
    print("      {:>12} {:>8} {:>9} {:>9} {:>10} {:>8} {:>7}".format(
        "target band", "n", "DP(std)", "DP(dro)", "DP(adapt)", "asym", "robust"))

    rows = []
    taus = []
    # calibrate the detector threshold on the SOURCE band split in half
    h = np.where(src)[0]
    RNG.shuffle(h)
    a_half, b_half = h[:len(h)//2], h[len(h)//2:]
    null_stat = group_asymmetry(model.predict_proba(M[a_half])[:, 1], A[a_half],
                                model.predict_proba(M[b_half])[:, 1], A[b_half])
    tau = max(3.0 * null_stat, 0.01)
    print(f"      (detector null on source split = {null_stat:.4f}, tau = {tau:.4f})")

    for lo, hi in BANDS[1:]:
        m = (age >= lo) & (age < hi)
        Xt, yt, At = M[m], y[m], A[m]
        sc = model.predict_proba(Xt)[:, 1]
        p_std = apply_thresholds(sc, At, t_std)
        p_dro = apply_thresholds(sc, At, t_dro)
        stat = group_asymmetry(ssc, As, sc, At)
        use_dro = stat > tau
        p_ad = apply_thresholds(sc, At, t_dro if use_dro else t_std)
        r = {"band": f"{lo}-{hi-1}", "n": int(m.sum()),
             "dp_std": dp_gap(p_std, At), "dp_dro": dp_gap(p_dro, At),
             "dp_adaptive": dp_gap(p_ad, At),
             "acc_std": accuracy(p_std, yt), "acc_dro": accuracy(p_dro, yt),
             "acc_adaptive": accuracy(p_ad, yt),
             "asymmetry": stat, "used_dro": bool(use_dro)}
        rows.append(r)
        print("      {:>12} {:>8,} {:>9.4f} {:>9.4f} {:>10.4f} {:>8.4f} {:>7}".format(
            r["band"], r["n"], r["dp_std"], r["dp_dro"], r["dp_adaptive"],
            stat, "YES" if use_dro else "no"))

    src_dp = dp_gap(apply_thresholds(ssc, As, t_std), As)
    worst_std = max(r["dp_std"] for r in rows)
    worst_dro = max(r["dp_dro"] for r in rows)
    worst_ad = max(r["dp_adaptive"] for r in rows)

    print("\n[4/4] Summary on real data")
    print(f"      DP gap on SOURCE after repair        : {src_dp:.4f}")
    print(f"      WORST DP gap on shifted bands        : {worst_std:.4f}  "
          f"({worst_std/max(src_dp,1e-9):.1f}x decay)")
    print(f"      WORST with DRO thresholds            : {worst_dro:.4f}")
    print(f"      WORST with adaptive (ours)           : {worst_ad:.4f}")
    print(f"      mean accuracy  std {np.mean([r['acc_std'] for r in rows]):.4f}  "
          f"dro {np.mean([r['acc_dro'] for r in rows]):.4f}  "
          f"adaptive {np.mean([r['acc_adaptive'] for r in rows]):.4f}")

    print("")
    print("[3b] CONTROL: a real shift that should NOT be group-asymmetric")
    print("     Splitting on fnlwgt (census sampling weight, a survey artifact).")
    qs = np.quantile(fnl, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ctrl_src = (fnl >= qs[0]) & (fnl < qs[1])
    Xc, yc, Ac = M[ctrl_src], y[ctrl_src], A[ctrl_src]
    mc = LogisticRegression(max_iter=3000).fit(Xc, yc)
    csc = mc.predict_proba(Xc)[:, 1]
    tc_std = fit_standard(csc, yc, Ac)
    nxt_c = (fnl >= qs[1]) & (fnl < qs[2])
    envs_c = [(csc, yc, Ac),
              (mc.predict_proba(M[nxt_c])[:, 1], y[nxt_c], A[nxt_c])]
    tc_dro = fit_dro(envs_c)

    print("      {:>14} {:>8} {:>9} {:>10} {:>8} {:>7}".format(
        "fnlwgt band", "n", "DP(std)", "DP(adapt)", "asym", "robust"))
    ctrl_rows = []
    for i in range(2, 5):
        m = (fnl >= qs[i]) & (fnl < qs[i + 1])
        sc = mc.predict_proba(M[m])[:, 1]
        At_, yt_ = A[m], y[m]
        p_std = apply_thresholds(sc, At_, tc_std)
        stat = group_asymmetry(csc, Ac, sc, At_)
        use = stat > tau
        p_ad = apply_thresholds(sc, At_, tc_dro if use else tc_std)
        r = {"band": f"q{i}-q{i+1}", "n": int(m.sum()),
             "dp_std": dp_gap(p_std, At_), "dp_adaptive": dp_gap(p_ad, At_),
             "asymmetry": stat, "used_dro": bool(use)}
        ctrl_rows.append(r)
        print("      {:>14} {:>8,} {:>9.4f} {:>10.4f} {:>8.4f} {:>7}".format(
            r["band"], r["n"], r["dp_std"], r["dp_adaptive"], stat,
            "YES" if use else "no"))

    fired = sum(r["used_dro"] for r in ctrl_rows)
    print(f"      detector fired on {fired}/{len(ctrl_rows)} control bands "
          f"(age axis: {sum(r['used_dro'] for r in rows)}/{len(rows)})")
    if fired < len(ctrl_rows):
        print("      -> the detector DISCRIMINATES: it abstains on symmetric shift")
    else:
        print("      -> the detector fires on BOTH axes; no specificity shown here")

    with open(os.path.join(OUT, "results_real.json"), "w") as f:
        json.dump({"dataset": "UCI Adult (OpenML id=1590, version 2)",
                   "source_band": "17-29", "rows": rows,
                   "source_dp_after_repair": src_dp,
                   "worst_dp_standard": worst_std, "worst_dp_dro": worst_dro,
                   "worst_dp_adaptive": worst_ad,
                   "thresholds_standard": list(t_std),
                   "thresholds_dro": list(t_dro), "tau": tau,
                   "control_fnlwgt_shift": ctrl_rows}, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    bands = [r["band"] for r in rows]
    ax[0].plot(bands, [r["dp_std"] for r in rows], marker="o", label="standard")
    ax[0].plot(bands, [r["dp_dro"] for r in rows], marker="s", label="DRO")
    ax[0].plot(bands, [r["dp_adaptive"] for r in rows], marker="^",
               label="adaptive (ours)")
    ax[0].axhline(src_dp, ls="--", c="gray", label="source (fitted)")
    ax[0].set_xlabel("target age band (real covariate shift)")
    ax[0].set_ylabel("demographic parity gap")
    ax[0].set_title("UCI Adult: fairness repair under real shift")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)

    ax[1].bar(bands, [r["asymmetry"] for r in rows])
    ax[1].axhline(tau, ls="--", c="red", label=f"detector tau={tau:.3f}")
    ax[1].set_xlabel("target age band")
    ax[1].set_ylabel("group-asymmetry statistic")
    ax[1].set_title("Label-free shift detector")
    ax[1].legend()
    ax[1].grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "figure_real_shift.png"), dpi=140)
    print("\nDone. Wrote results_real.json and figure_real_shift.png")


if __name__ == "__main__":
    main()
