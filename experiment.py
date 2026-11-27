"""
Does Post-Processing Fairness Survive Distribution Shift?

THE INTERSECTION
----------------
Post-processing is the cheapest way to make a trained model fair: leave the model
alone, just adjust decision thresholds per group. Its appeal is that you never
retrain.

But thresholds are FITTED ON THE SOURCE DISTRIBUTION. Han Zhao's other research
line is domain adaptation -- what happens under distribution shift. Nobody has
systematically asked: DO POST-PROCESSING FAIRNESS REPAIRS SURVIVE SHIFT?

This experiment answers that, and proposes a fix.

CONTRIBUTION
------------
1. Measure fairness decay of standard post-processing under three shift types.
2. Propose DRO-threshold: choose thresholds that minimise WORST-CASE violation
   over a plausible shift set, instead of optimising the source distribution.
3. Show the robustness/accuracy price of doing so.

Runtime ~45 s, CPU, no download.
"""

import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG = np.random.default_rng(11)
OUT = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# Data with a controllable shift knob
# ---------------------------------------------------------------------------
def make_pop(n, shift_type="none", strength=0.0):
    """
    A: sensitive group. Base rates and feature means differ mildly by group.
    shift_type:
      covariate  - feature distribution moves
      label      - P(y) moves
      group      - group proportion moves
    """
    pA = 0.5 + (strength * 0.35 if shift_type == "group" else 0.0)
    A = (RNG.uniform(size=n) < pA).astype(int)

    # strong group structure, so the raw model is genuinely unfair to begin with
    mu = 2.2 * A
    if shift_type == "covariate":
        # GROUP-ASYMMETRIC shift: only group 1 moves. This is what actually
        # breaks per-group thresholds -- a symmetric shift moves both groups
        # together and the fitted gap survives.
        mu = mu - strength * 2.4 * A
    x1 = RNG.normal(mu, 1.0, n)
    x2 = RNG.normal(1.2 * A, 1.0, n)

    logit = 1.3 * x1 + 0.9 * x2 - 1.6
    if shift_type == "label":
        # asymmetric label shift: base rate falls for group 1 only
        logit = logit - strength * 2.6 * A
    p = 1 / (1 + np.exp(-logit))
    y = (RNG.uniform(size=n) < p).astype(int)
    return np.column_stack([x1, x2]), y, A


# ---------------------------------------------------------------------------
# Fairness metrics
# ---------------------------------------------------------------------------
def dp_gap(pred, A):
    """Demographic parity gap."""
    if len(np.unique(A)) < 2:
        return 0.0
    return float(abs(pred[A == 0].mean() - pred[A == 1].mean()))


def eo_gap(pred, y, A):
    """Equal-opportunity gap (TPR difference)."""
    g = []
    for a in (0, 1):
        m = (A == a) & (y == 1)
        g.append(pred[m].mean() if m.sum() > 5 else np.nan)
    if np.isnan(g).any():
        return 0.0
    return float(abs(g[0] - g[1]))


def accuracy(pred, y):
    return float((pred == y).mean())


# ---------------------------------------------------------------------------
# Post-processing: per-group thresholds
# ---------------------------------------------------------------------------
def apply_thresholds(scores, A, t):
    return (scores >= np.where(A == 1, t[1], t[0])).astype(int)


def fit_standard(scores, y, A, grid=41, lam=6.0):
    """Classic post-processing: optimise accuracy - lam * DP gap on the SOURCE."""
    ts = np.linspace(0.1, 0.9, grid)
    best, best_v = (0.5, 0.5), -1e9
    for t0 in ts:
        for t1 in ts:
            pred = apply_thresholds(scores, A, (t0, t1))
            v = accuracy(pred, y) - lam * dp_gap(pred, A)
            if v > best_v:
                best_v, best = v, (t0, t1)
    return best


def fit_dro(model, grid=41, lam=6.0, n=3000):
    """
    CONTRIBUTION: choose thresholds minimising the WORST-CASE objective across a
    set of plausible shifted populations, rather than optimising the source.
    The shift set is a modelling assumption, exactly as in distributionally
    robust optimisation -- we use mild shifts of each type.
    """
    envs = []
    for st in ["none", "covariate", "label", "group"]:
        for s in ([0.0] if st == "none" else [0.3, 0.6]):
            Xe, ye, Ae = make_pop(n, st, s)
            envs.append((model.predict_proba(Xe)[:, 1], ye, Ae))

    ts = np.linspace(0.1, 0.9, grid)
    best, best_v = (0.5, 0.5), -1e9
    for t0 in ts:
        for t1 in ts:
            worst = 1e9
            for sc, ye, Ae in envs:
                pred = apply_thresholds(sc, Ae, (t0, t1))
                worst = min(worst, accuracy(pred, ye) - lam * dp_gap(pred, Ae))
            if worst > best_v:
                best_v, best = worst, (t0, t1)
    return best


# ---------------------------------------------------------------------------
# CONTRIBUTION 2: targeted robustness.
# Blanket DRO is over-conservative because it pays for shift types that never
# break the repair. Detect the one that DOES -- group-asymmetric covariate
# shift -- from UNLABELLED target data, and switch rules only then.
# ---------------------------------------------------------------------------
def group_asymmetry_statistic(model, Xs, As, Xt, At):
    """
    Per-group mean SCORE displacement between source and target, using no
    labels. Group-asymmetric covariate shift moves one group's score
    distribution relative to the other; symmetric shift moves both together.

    Returns |displacement(group 0) - displacement(group 1)| -- large exactly
    when per-group thresholds are being invalidated.
    """
    ss = model.predict_proba(Xs)[:, 1]
    st = model.predict_proba(Xt)[:, 1]
    disp = []
    for a in (0, 1):
        ms, mt = (As == a), (At == a)
        if ms.sum() < 10 or mt.sum() < 10:
            return 0.0
        disp.append(float(st[mt].mean() - ss[ms].mean()))
    return float(abs(disp[0] - disp[1]))


def adaptive_thresholds(model, Xs, As, Xt, At, t_std, t_dro, tau=0.06):
    """Use robust thresholds ONLY when group-asymmetric shift is detected."""
    stat = group_asymmetry_statistic(model, Xs, As, Xt, At)
    return (t_dro if stat > tau else t_std), stat


def main():
    print("=" * 78)
    print("Does Post-Processing Fairness Survive Distribution Shift?")
    print("=" * 78)

    print("\n[1/3] Training base model on source distribution ...")
    Xs, ys, As = make_pop(6000, "none", 0.0)
    model = LogisticRegression(max_iter=2000).fit(Xs, ys)
    src_scores = model.predict_proba(Xs)[:, 1]

    raw = (src_scores >= 0.5).astype(int)
    print(f"      source accuracy (no repair): {accuracy(raw, ys):.4f}   "
          f"DP gap: {dp_gap(raw, As):.4f}")

    t_std = fit_standard(src_scores, ys, As)
    pred = apply_thresholds(src_scores, As, t_std)
    print(f"      after standard post-processing: acc {accuracy(pred, ys):.4f}   "
          f"DP gap {dp_gap(pred, As):.4f}   thresholds {t_std[0]:.2f}/{t_std[1]:.2f}")

    print("\n[2/3] Fitting shift-robust (DRO) thresholds ...")
    t_dro = fit_dro(model)
    pred = apply_thresholds(src_scores, As, t_dro)
    print(f"      DRO thresholds {t_dro[0]:.2f}/{t_dro[1]:.2f}  ->  "
          f"source acc {accuracy(pred, ys):.4f}   DP gap {dp_gap(pred, As):.4f}")

    print("\n[3/3] Evaluating both under increasing shift ...")
    strengths = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    results = {}
    for st in ["covariate", "label", "group"]:
        rows = []
        print(f"\n      --- {st} shift ---")
        print("      {:>6} {:>9} {:>9} {:>10} {:>9} {:>7}".format(
            "s", "DP(std)", "DP(dro)", "DP(adapt)", "asym", "robust"))
        for s in strengths:
            Xt, yt, At = make_pop(6000, st, s)
            sc = model.predict_proba(Xt)[:, 1]
            p_std = apply_thresholds(sc, At, t_std)
            p_dro = apply_thresholds(sc, At, t_dro)
            t_ad, stat = adaptive_thresholds(model, Xs, As, Xt, At, t_std, t_dro)
            p_ad = apply_thresholds(sc, At, t_ad)
            row = {
                "strength": s,
                "dp_std": dp_gap(p_std, At), "dp_dro": dp_gap(p_dro, At),
                "dp_adaptive": dp_gap(p_ad, At),
                "eo_std": eo_gap(p_std, yt, At), "eo_dro": eo_gap(p_dro, yt, At),
                "acc_std": accuracy(p_std, yt), "acc_dro": accuracy(p_dro, yt),
                "acc_adaptive": accuracy(p_ad, yt),
                "asymmetry_stat": stat, "used_dro": bool(t_ad == t_dro),
            }
            rows.append(row)
            print("      {:>6.1f} {:>9.4f} {:>9.4f} {:>10.4f} {:>9.4f} {:>7}".format(
                s, row["dp_std"], row["dp_dro"], row["dp_adaptive"],
                row["asymmetry_stat"], "YES" if row["used_dro"] else "no"))
        results[st] = rows

    # headline numbers
    summary = {}
    for st, rows in results.items():
        base = rows[0]["dp_std"]
        worst_std = max(r["dp_std"] for r in rows)
        worst_dro = max(r["dp_dro"] for r in rows)
        worst_ad = max(r["dp_adaptive"] for r in rows)
        summary[st] = {
            "dp_at_source": base,
            "worst_dp_standard": worst_std,
            "worst_dp_dro": worst_dro,
            "worst_dp_adaptive": worst_ad,
            "decay_factor_standard": (worst_std / base) if base > 1e-6 else None,
            "improvement": (worst_std - worst_dro),
        }
        print("      {:>11}: worst DP   standard {:.4f}   blanket-DRO {:.4f}   adaptive {:.4f}".format(st, worst_std, worst_dro, worst_ad))

    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump({"thresholds_standard": list(t_std),
                   "thresholds_dro": list(t_dro),
                   "by_shift": results, "summary": summary}, f, indent=2)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, st in zip(axes, results):
        rows = results[st]
        ax.plot([r["strength"] for r in rows], [r["dp_std"] for r in rows],
                marker="o", label="standard post-proc")
        ax.plot([r["strength"] for r in rows], [r["dp_dro"] for r in rows],
                marker="s", label="DRO thresholds (ours)")
        ax.set_title(f"{st} shift")
        ax.set_xlabel("shift strength")
        ax.set_ylabel("demographic parity gap")
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "figure_shift.png"), dpi=140)
    print("\nDone. Wrote results.json and figure_shift.png")


if __name__ == "__main__":
    main()
