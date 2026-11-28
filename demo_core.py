"""A fairness repair fitted on the source, then moved to a shifted target.

Population, thresholds, DRO fit and the detection statistic are the real ones
from experiment.py.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression

import experiment as ex

TITLE = "What a marginal fairness repair leaves behind"

INTRO = """Post-processing fairness picks a decision threshold per group so the
parity gap closes on the data you have. Deploy it somewhere the distribution
has moved and the gap can reopen — but only for one kind of move.

**Pick a shift type and turn the strength up.** Only group-asymmetric
*covariate* shift breaks the repair, and the statistic that detects it needs no
target labels at all."""

NOTE = """A smaller threshold grid makes the fit faster and slightly coarser."""

SHIFTS = ["covariate", "label", "group"]
SHIFT_TEXT = {
    "covariate": "only group 1's features move (group-asymmetric)",
    "label": "only group 1's base rate falls",
    "group": "the group proportion changes",
}

EXPLAIN = r"""**What the experiment does.** It fits a per-group decision
threshold so the demographic parity gap closes on the source data, then moves
the population and measures again — once for each kind of distribution shift.

**The left panel** is the parity gap on the target as the shift strengthens. A
repair that survives stays flat. The source-fitted rule climbs steeply under
covariate shift: the gap it closed has reopened.

**The right panel** is what robustness costs, in target accuracy. The robust
rule gives up accuracy to hold the gap — which is exactly why you would not
want it applied everywhere by default.

**The statistic** below the table is computed from **unlabelled** target data.
No target labels are needed, and it is what lets the targeted rule switch to
robust thresholds only when they are warranted.

**What to try.** Run `label` and `group` shift at full strength: the repair
barely moves and the statistic stays below its threshold. Then switch to
`covariate` — the gap blows open and the statistic fires. **One shift type out
of three does all the damage.**"""

CONTROLS = [
    {"id": "shift", "label": "Shift type", "type": "dropdown",
     "choices": SHIFTS, "value": "covariate"},
    {"id": "strength", "label": "Shift strength", "type": "slider",
     "min": 0.0, "max": 1.0, "step": 0.05, "value": 0.6},
    {"id": "lam", "label": "λ — how hard the repair pushes",
     "type": "slider", "min": 1.0, "max": 12.0, "step": 0.5, "value": 6.0},
    {"id": "grid", "label": "Threshold grid", "type": "slider",
     "min": 15, "max": 41, "step": 2, "value": 25},
    {"id": "n", "label": "Population size", "type": "slider",
     "min": 1500, "max": 6000, "step": 500, "value": 3000},
]

ACTIONS = [{"id": "run", "label": "Fit the repair and move the distribution",
            "primary": True}]

_FIT = {}


def fitted(lam, grid, n):
    key = (float(lam), int(grid), int(n))
    if key not in _FIT:
        Xs, ys, As = ex.make_pop(n, "none", 0.0)
        model = LogisticRegression(max_iter=2000).fit(Xs, ys)
        ss = model.predict_proba(Xs)[:, 1]
        t_std = ex.fit_standard(ss, ys, As, grid=grid, lam=lam)
        t_dro = ex.fit_dro(model, grid=grid, lam=lam, n=max(n // 2, 1000))
        _FIT.clear()
        _FIT[key] = (model, Xs, ys, As, t_std, t_dro)
    return _FIT[key]


def run(shift, strength, lam, grid, n):
    plt.close("all")
    grid, n = int(grid), int(n)
    model, Xs, ys, As, t_std, t_dro = fitted(lam, grid, n)

    Xt, yt, At = ex.make_pop(n, shift, strength)
    st = model.predict_proba(Xt)[:, 1]
    t_ada, stat = ex.adaptive_thresholds(model, Xs, As, Xt, At, t_std, t_dro)
    rules = {"source-fitted repair": t_std,
             "blanket DRO repair": t_dro,
             "targeted (ours)": t_ada}

    ss = model.predict_proba(Xs)[:, 1]
    md = [f"Shift: **{shift}** — {SHIFT_TEXT[shift]} — at strength "
          f"{strength:.2f}.\n",
          "| rule | thresholds | target accuracy | target DP gap | "
          "target EO gap | source accuracy | source DP gap |",
          "|---|---|---|---|---|---|---|"]
    gaps = {}
    for name, t in rules.items():
        pred = ex.apply_thresholds(st, At, t)
        sp = ex.apply_thresholds(ss, As, t)
        gaps[name] = ex.dp_gap(pred, At)
        md.append(f"| {name} | ({t[0]:.2f}, {t[1]:.2f}) | "
                  f"{ex.accuracy(pred, yt):.4f} | {gaps[name]:.4f} | "
                  f"{ex.eo_gap(pred, yt, At):.4f} | "
                  f"{ex.accuracy(sp, ys):.4f} | {ex.dp_gap(sp, As):.4f} |")

    md.append(f"\nGroup-asymmetry statistic on **unlabelled** target data: "
              f"**{stat:.4f}** (switch threshold 0.06), so the targeted rule "
              f"used the "
              f"**{'robust' if stat > 0.06 else 'source-fitted'}** thresholds.")
    if shift == "covariate" and strength > 0.3:
        md.append(f"\nThis is the case that breaks the repair: the "
                  f"source-fitted thresholds leave a DP gap of "
                  f"**{gaps['source-fitted repair']:.4f}** on the target "
                  f"against **{gaps['blanket DRO repair']:.4f}** for the "
                  f"robust rule. The other two shift types barely move it, "
                  f"which is why paying for blanket robustness everywhere is "
                  f"wasteful.")

    strengths = np.linspace(0, 1.0, 9)
    curves = {k: [] for k in rules}
    accs = {k: [] for k in rules}
    for s in strengths:
        Xe, ye, Ae = ex.make_pop(n, shift, float(s))
        se = model.predict_proba(Xe)[:, 1]
        t_a, _ = ex.adaptive_thresholds(model, Xs, As, Xe, Ae, t_std, t_dro)
        for name, t in (("source-fitted repair", t_std),
                        ("blanket DRO repair", t_dro),
                        ("targeted (ours)", t_a)):
            pred = ex.apply_thresholds(se, Ae, t)
            curves[name].append(ex.dp_gap(pred, Ae))
            accs[name].append(ex.accuracy(pred, ye))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
    for name in rules:
        ax[0].plot(strengths, curves[name], marker="o", lw=1.8, label=name)
    ax[0].axvline(strength, color="red", ls=":", lw=1.3, label="your setting")
    ax[0].set_xlabel(f"{shift} shift strength")
    ax[0].set_ylabel("demographic parity gap on the target")
    ax[0].set_title("Does the repair survive?")
    ax[0].legend(fontsize=7)
    ax[0].grid(alpha=.3)
    for name in rules:
        ax[1].plot(strengths, accs[name], marker="s", lw=1.8, label=name)
    ax[1].set_xlabel(f"{shift} shift strength")
    ax[1].set_ylabel("accuracy on the target")
    ax[1].set_title("What robustness costs")
    ax[1].legend(fontsize=7)
    ax[1].grid(alpha=.3)
    fig.tight_layout()
    return "\n".join(md), fig


def call(action, v):
    return run(v["shift"], v["strength"], v["lam"], v["grid"], v["n"])
