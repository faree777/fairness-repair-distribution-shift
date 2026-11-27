# What a Marginal Fairness Repair Leaves Behind

*Intersections, distribution shift, and why the in-sample number lies.*

A fairness repair is fitted and audited on one protected attribute, because that
is the attribute compliance names. People belong to intersections of several.
This measures the distance between what the audit reports and what the worst-off
subgroup actually experiences, then measures what it costs to close it.

![Architecture diagram](architecture.png)

## What it found

**The audit reads near-zero while the intersections stay severe.** A standard
post-processing repair fitted on `sex` only, UCI Adult:

| group definition | gap before | gap after |
|---|---|---|
| **sex (audited)** | 0.1912 | **0.0006** |
| race (not audited) | 0.1418 | 0.1165 |
| sex × race | 0.2554 | 0.1552 |
| **sex × race × age** | 0.5589 | **0.3487** |

That is a **553×** gap between the number the audit reports and the number the
deepest intersection lives with. The repair is not failing: it is succeeding at
exactly the thing it was asked to do, and the thing it was asked to do is not the
thing anyone cares about.

**Repairing at the intersections works, and the obvious objection is right too.**
The objection is that intersections are small, so per-cell thresholds will
overfit. Both effects are real and both were measured. On held-out data over five
seeds, intersectional thresholds cut the deepest intersection from **0.4705 to
0.2636** with disjoint intervals, at a cost of **0.0352** accuracy. So the 553×
gap is a choice of granularity, not a law. The residual is still **33×** the
audited gap.

**The repair fits far better than it generalises.** In-sample the deepest
intersection reads **0.0214**; held out it is **0.2636**, a **12.3×** inflation.
The inflation is concentrated in small cells, with mean error **0.0720** in cells
under 200 rows against **0.0213** above, and `corr(log n, error) = −0.385`.

The practical consequence is a reporting rule: **any per-cell fairness repair
must be reported out of sample**, because quantile matching guarantees the
in-sample number by construction. An in-sample intersectional fairness number is
not evidence of anything.

![Intersectional gaps before and after repair](figure_intersectional.png)

## The distribution-shift arm

The companion strand asks whether a repair survives the data moving under it. It
does not: the fairness gap decays sharply under shift, and the decay is strongly
asymmetric. Isolating *which* shifts break a repair, by contrasting against a
symmetric shift the synthetic arm can construct and the real arm cannot, gives a
diagnosis rather than just a warning. A blanket robustness approach is also
measured and comes out costly, around a 10× penalty on shift types that were
harmless to begin with, which is the argument for targeting rather than armouring
everything.

## Scope

| | |
|---|---|
| **data** | **UCI Adult**, 48,842 rows, 87 features |
| **groups** | `sex`, `race`, four age bands, giving 40 intersectional cells of size 3 to 11,449 |
| **model** | logistic regression with threshold post-processing |
| **metric** | demographic parity, the positive-rate gap, only |
| **replication** | 5 seeds, 40% held out, 95% CIs |
| **shows** | marginal repairs leave intersections broken, and repairing deeper works but generalises poorly |
| **does not show** | equalised odds or calibration, more than three attributes, or whether pooling and shrinkage recover the in-sample performance |

## Honest positioning

The headline phenomenon is known. Robust and target-aware post-processing already
exist, and work such as [Dr. FERMI](https://arxiv.org/pdf/2309.11682) reports that
post-processing fixes often fail to transfer across US states. What this adds is
narrow and worth stating plainly: a magnitude on real census data with the fitting
protocol stated explicitly, the group-asymmetry diagnosis that isolates which
shifts do the damage, and a negative result on blanket robustness. That is a
careful reproduction with one new diagnostic angle. It is not a new method.

## Running it

```bash
pip install -r requirements.txt
python experiment.py                           # fairness under distribution shift
python experiment_intersectional.py            # what a marginal repair leaves behind
python experiment_intersectional_repair.py     # repairing at the intersections
python experiment_concept.py                   # concept shift arm
python experiment_real.py                      # real-data arm
```

| script | runtime | outputs |
|---|---|---|
| `experiment.py` | ~45 s | `results.json`, `figure_shift.png` |
| `experiment_intersectional.py` | ~2 min | `results_intersectional.json`, `figure_intersectional.png` |
| `experiment_intersectional_repair.py` | ~3 min | `results_intersectional_repair.json`, `figure_intersectional_repair.png` |
| `experiment_concept.py` | ~2 min | `results_concept.json`, `figure_concept.png` |
| `experiment_real.py` | ~90 s | `results_real.json`, `figure_real_shift.png` |

CPU only. UCI Adult downloads once, about 5 MB, and is cached.

## Full write-up

The complete report, with the full intersection table, the shift sweep and the
out-of-sample analysis, is in **[report.pdf](report.pdf)**. The architecture
diagram is also available as [architecture.pdf](architecture.pdf). The report’s closing section states the limitations of every result in full.
