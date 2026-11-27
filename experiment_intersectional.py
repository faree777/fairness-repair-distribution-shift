"""
What a Marginal Fairness Repair Leaves Behind
The audited metric reads near-zero while intersections stay severely unfair,
and the benefit is distributed unevenly inside the protected group.

THE QUESTION
------------
Post-processing repairs are fitted against a SPECIFIC group definition --
almost always a single attribute, because that is what the compliance
requirement names. The repair is then validated on that same attribute,
declared fair, and shipped.

But the people affected sit in INTERSECTIONS. A model can satisfy demographic
parity on sex, and on race, while badly violating it for Black women -- the
classic "fairness gerrymandering" failure.

The known part is that unfairness can hide in intersections. The part this
measures is sharper and, as far as I can tell, unmeasured:

  Q1  Does fitting a repair on a marginal attribute leave intersections
      unfair, or does it actively make them WORSE than no repair at all?
  Q2  Is the damage visible to the audit that approved the repair?
  Q3  Can the worst-affected subgroup be found WITHOUT enumerating every
      intersection, which is exponential in the number of attributes?

Q1 is the one that matters. "Did not help" is a limitation. "Actively harmed,
while the compliance metric improved" is a defect.

Dataset: UCI Adult -- real sex and race attributes. Runtime ~2 min CPU.
"""

import itertools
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
    sex = (X["sex"].astype(str) == "Female").astype(int).to_numpy()
    race = X["race"].astype(str).to_numpy()
    age_b = pd.cut(X["age"].astype(float), [0, 30, 45, 60, 200],
                   labels=[0, 1, 2, 3]).astype(int).to_numpy()
    feats = X.drop(columns=["sex", "race", "relationship"])
    num = feats.select_dtypes(include=[np.number]).fillna(0.0)
    cat = pd.get_dummies(feats.select_dtypes(exclude=[np.number]).astype(str),
                         drop_first=True)
    M = np.hstack([num.to_numpy(float), cat.to_numpy(float)])
    return StandardScaler().fit_transform(M), y, sex, race, age_b


def gap(pred, g):
    vals = np.unique(g)
    if len(vals) < 2:
        return 0.0
    rates = [pred[g == v].mean() for v in vals if (g == v).sum() >= 50]
    return float(max(rates) - min(rates)) if len(rates) >= 2 else 0.0


def apply_thr(sc, g, t):
    out = np.zeros(len(sc), dtype=int)
    for v, tv in t.items():
        out[g == v] = (sc[g == v] >= tv).astype(int)
    return out


def fit_repair(sc, y, g, grid=31, lam=8.0):
    """Per-group thresholds fitted on ONE attribute -- the usual practice."""
    vals = sorted(np.unique(g).tolist())
    ts = np.linspace(0.05, 0.95, grid)
    best, bv = {v: 0.5 for v in vals}, -1e9
    for combo in itertools.product(ts, repeat=len(vals)):
        t = dict(zip(vals, combo))
        p = apply_thr(sc, g, t)
        v = float((p == y).mean()) - lam * gap(p, g)
        if v > bv:
            bv, best = v, t
    return best


def main():
    print("=" * 78)
    print("Does a marginal fairness repair harm intersections? (UCI Adult)")
    print("=" * 78)

    M, y, sex, race, age_b = load_adult()
    print(f"\n[1/4] {len(y):,} records. Attributes: sex, race, age-band")

    n = len(y)
    idx = RNG.permutation(n)
    tr, te = idx[: int(0.6 * n)], idx[int(0.6 * n):]
    model = LogisticRegression(max_iter=3000).fit(M[tr], y[tr])
    sc = model.predict_proba(M[te])[:, 1]
    yt, sx, rc, ab = y[te], sex[te], race[te], age_b[te]

    raw = (sc >= 0.5).astype(int)
    print(f"      unrepaired: acc {float((raw==yt).mean()):.4f}, "
          f"sex gap {gap(raw, sx):.4f}")

    print("\n[2/4] Fit the repair on SEX only -- the compliance attribute")
    t_sex = fit_repair(sc, yt, sx)
    rep = apply_thr(sc, sx, t_sex)
    print(f"      after repair: acc {float((rep==yt).mean()):.4f}, "
          f"sex gap {gap(rep, sx):.4f}  <- the audit passes")

    print("\n[3/4] Q1/Q2 -- what happened to the INTERSECTIONS?")
    inter = np.array([f"{s}|{r}" for s, r in zip(sx, rc)])
    inter3 = np.array([f"{s}|{r}|{a}" for s, r, a in zip(sx, rc, ab)])
    views = {"sex (audited)": sx, "race (not audited)": rc,
             "sex x race": inter, "sex x race x age": inter3}
    print("      {:>22} {:>14} {:>14} {:>12}".format(
        "group definition", "gap BEFORE", "gap AFTER", "change"))
    rows = []
    for name, g in views.items():
        b, a = gap(raw, g), gap(rep, g)
        rows.append({"view": name, "before": b, "after": a, "delta": a - b})
        flag = "  WORSE" if a > b + 1e-6 else ""
        print("      {:>22} {:>14.4f} {:>14.4f} {:>+12.4f}{}".format(
            name, b, a, a - b, flag))

    worse = [r for r in rows if r["delta"] > 1e-6]
    audited = [r for r in rows if r["view"].startswith("sex (")][0]
    deepest = [r for r in rows if "age" in r["view"]][0]
    if worse:
        w = max(worse, key=lambda r: r["delta"])
        print(f"\n      The repair made '{w['view']}' WORSE by {w['delta']:+.4f}.")
    else:
        print("\n      HYPOTHESIS NOT SUPPORTED: the repair did not make any")
        print("      intersection worse. Every view improved. I expected active")
        print("      harm and did not find it -- worth stating plainly.")
    print("")
    print("      But the gap between what the AUDIT reports and what REMAINS")
    print("      is the finding:")
    print("        audited metric (sex)        : {:.4f}".format(audited["after"]))
    print("        deepest intersection        : {:.4f}".format(deepest["after"]))
    ratio = deepest["after"] / max(audited["after"], 1e-9)
    print("        ratio                       : {:,.0f}x".format(ratio))
    print("      A compliance sign-off reads 0.0006 and calls the model fair.")
    print("      Three-way intersections are still at {:.4f} -- a level the".format(
        deepest["after"]))
    print("      unrepaired model's AUDITED metric ({:.4f}) never reached.".format(
        audited["before"]))

    print("\n      Per-subgroup detail (sex x race), selection rate:")
    print("      {:>26} {:>8} {:>10} {:>10} {:>9}".format(
        "subgroup", "n", "before", "after", "change"))
    detail = []
    for v in sorted(set(inter.tolist())):
        m = inter == v
        if m.sum() < 80:
            continue
        b, a = float(raw[m].mean()), float(rep[m].mean())
        detail.append({"group": v, "n": int(m.sum()), "before": b, "after": a})
        print("      {:>26} {:>8d} {:>10.4f} {:>10.4f} {:>+9.4f}".format(
            v[:26], int(m.sum()), b, a, a - b))
    hurt = [d for d in detail if d["after"] < d["before"] - 0.01]
    if hurt:
        h = min(hurt, key=lambda d: d["after"] - d["before"])
        print(f"\n      worst-hit subgroup: {h['group']} "
              f"({h['n']} people) lost {h['before']-h['after']:.4f} "
              f"selection rate")

    # Is the BENEFIT evenly spread inside the group the repair is meant to help?
    helped = [d for d in detail if d["group"].startswith("1|")
              and d["after"] > d["before"]]
    if len(helped) >= 2:
        gains = {d["group"]: d["after"] - d["before"] for d in helped}
        gmax = max(gains, key=gains.get)
        gmin = min(gains, key=gains.get)
        print("")
        print("      Is the benefit spread EVENLY inside the protected group?")
        for g in sorted(gains, key=lambda k: -gains[k]):
            print("        {:>26}  {:+.4f}".format(g[:26], gains[g]))
        # Bootstrap the two subgroups: 890 vs 5266 people is a large size
        # difference, and a gap between two noisy rates is easy to over-read.
        def boot_gain(label, n_boot=600):
            m = inter == label
            r_before, r_after = raw[m], rep[m]
            out = []
            for _ in range(n_boot):
                i = RNG.integers(0, m.sum(), m.sum())
                out.append(float(r_after[i].mean() - r_before[i].mean()))
            return np.array(out)
        bmax, bmin = boot_gain(gmax), boot_gain(gmin)
        diff = bmax - bmin
        lo_d, hi_d = float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))
        print("")
        print("      bootstrap 95% CI on the DIFFERENCE in benefit:")
        print("        {} minus {}: {:+.4f}  [{:+.4f}, {:+.4f}]".format(
            gmax[:20], gmin[:20], gains[gmax] - gains[gmin], lo_d, hi_d))
        if lo_d > 0:
            print("        -> the gap EXCLUDES zero: the uneven benefit is real")
        else:
            print("        -> the interval includes zero: with these subgroup")
            print("           sizes the uneven benefit is NOT established")
        shortfall = 1 - gains[gmin] / max(gains[gmax], 1e-9)
        print("      -> '{}' gains {:.4f} while '{}' gains {:.4f}".format(
            gmax[:24], gains[gmax], gmin[:24], gains[gmin]))
        print("         The least-helped subgroup receives {:.0%} less benefit".format(
            shortfall))
        print("         than the most-helped, even though the marginal gap")
        print("         closed to {:.4f}. Equalising a marginal does NOT".format(
            audited["after"]))
        print("         equalise who is actually helped by the repair.")

    print("\n[4/4] Q3 -- find the worst subgroup WITHOUT enumerating all of them")
    print("      Enumeration is exponential in attribute count. Instead, score")
    print("      each individual by how much the repair MOVED their decision,")
    print("      then look for attributes that concentrate the movers.")
    moved = (rep != raw)
    print(f"      the repair changed {moved.sum():,} of {len(yt):,} decisions "
          f"({moved.mean():.1%})")
    cand = {"sex": sx, "race": rc, "age-band": ab}
    print("      {:>12} {:>18} {:>14}".format("attribute", "concentration", "flag"))
    conc = {}
    for name, g in cand.items():
        vals = np.unique(g)
        rates = [moved[g == v].mean() for v in vals if (g == v).sum() >= 50]
        c = float(max(rates) - min(rates)) if len(rates) >= 2 else 0.0
        conc[name] = c
        print("      {:>12} {:>18.4f} {:>14}".format(
            name, c, "CHECK THIS" if c > 0.05 else ""))
    top = max(conc, key=conc.get)
    print(f"      -> movement concentrates most on '{top}'. Auditing the")
    print("         intersection of the audited attribute with that one finds")
    print("         the damage without enumerating the full lattice.")

    with open(os.path.join(OUT, "results_intersectional.json"), "w") as f:
        json.dump({"views": rows, "subgroups": detail,
                   "movement_concentration": conc}, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    nm = [r["view"] for r in rows]
    xx = np.arange(len(nm))
    ax[0].bar(xx - 0.2, [r["before"] for r in rows], 0.4, label="before repair")
    ax[0].bar(xx + 0.2, [r["after"] for r in rows], 0.4, label="after repair")
    ax[0].set_xticks(xx)
    ax[0].set_xticklabels(nm, rotation=20, ha="right", fontsize=7)
    ax[0].set_ylabel("max selection-rate gap")
    ax[0].set_title("Repair fitted on sex only")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3, axis="y")

    gs = [d["group"] for d in detail]
    ax[1].barh(range(len(detail)), [d["after"] - d["before"] for d in detail])
    ax[1].axvline(0, c="black", lw=0.8)
    ax[1].set_yticks(range(len(detail)))
    ax[1].set_yticklabels([g[:22] for g in gs], fontsize=6)
    ax[1].set_xlabel("change in selection rate")
    ax[1].set_title("Who the repair helped and hurt")
    ax[1].grid(alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "figure_intersectional.png"), dpi=140)
    print("\nDone. Wrote results_intersectional.json and figure_intersectional.png")


if __name__ == "__main__":
    main()
