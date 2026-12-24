"""Reproduce Tables 1-6 from the four CSV files in data/. No external data are used."""
import csv
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "data"
DRAWS, SEED = 10_000, 42
PENETRATION_MM = 10.0
RULES = ("Contact", "Skeleton", "Combined")
ALPHA = 0.55
THRESHOLDS = (0.384, 0.34250064499276567, 0.3087385934541217)
SELECTORS = ("Score", "Contact", "Skeleton", "Combined")
PIPELINES = ("Contact", "Skeleton", "PaCS-Grasp")
PANELS = ("Test", "Validation")
ARMS = ("A", "B", "C")
OUTCOMES = ("Stable candidate", "Top-1", "Candidate set")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(name, count):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    check(len(rows) == count, f"Unexpected record count in {name}")
    return rows


def display(title, header, rows):
    grid = [header, *rows]
    widths = [max(len(x) for x in col) for col in zip(*grid)]
    print("\n" + title)
    for i, row in enumerate(grid):
        print("  ".join(x.ljust(n) for x, n in zip(row, widths)).rstrip())
        if i == 0:
            print("  ".join("-" * n for n in widths))


def draws(n):
    return np.random.default_rng(SEED).integers(0, n, size=(DRAWS, n))


def interval(estimate, replicates, adjusted=False):
    # Both arguments are in percentage points.
    limits = [1.25, 98.75] if adjusted else [2.5, 97.5]
    lo, hi = np.percentile(replicates, limits, method="linear")
    value = f"{estimate:+.2f}" if abs(estimate) >= 0.005 else "0.00"
    return f"{value} ({lo:.2f}, {hi:.2f})"


def balanced(rows, seed):
    # Pair IDs preserve the original enumeration within each object and class.
    groups = defaultdict(lambda: [[], []])
    for row in sorted(rows, key=lambda r: r["pair_id"]):
        groups[row["object_id"]][int(row["same_mode"])].append(row)
    rng, sample = random.Random(seed), []
    for obj in sorted(groups):
        neg, pos = groups[obj]
        n = min(len(pos), len(neg), 200)
        if n:
            for pool in (pos, neg):
                sample.extend(rng.sample(pool, n) if len(pool) > n else pool)
    saved = {r["pair_id"] for r in rows if r["balanced_subset"] == "1"}
    check(saved == {r["pair_id"] for r in sample}, "Balanced subset mismatch")
    return sample


def arrays(rows):
    y = np.array([int(r["same_mode"]) for r in rows], dtype=bool)
    distances = np.array([[float(r[m.lower() + "_distance"]) for r in rows] for m in RULES])
    return y, distances


def auc(y, distance, weights):
    # Weighted Mann-Whitney statistic on negative distances, with half credit for ties.
    order = np.argsort(-distance, kind="mergesort")
    d, label = distance[order], y[order]
    starts = np.r_[0, np.flatnonzero(d[1:] != d[:-1]) + 1]
    w = weights[:, order]
    pos = np.add.reduceat(w * label, starts, axis=1)
    neg = np.add.reduceat(w * ~label, starts, axis=1)
    before = np.cumsum(neg, axis=1) - neg
    return (pos * (before + 0.5 * neg)).sum(1) / (pos.sum(1) * neg.sum(1))


def fit_threshold(y, distance):
    idx = np.argsort(distance, kind="mergesort")
    d = distance[idx]
    ends = np.flatnonzero(np.r_[d[1:] != d[:-1], True])
    tp = np.cumsum(y[idx])[ends]
    fp = ends + 1 - tp
    f1 = 2.0 * tp / (tp + fp + y.sum())
    ba = 0.5 * (tp / y.sum() + ((~y).sum() - fp) / (~y).sum())
    k = np.lexsort((d[ends], -ba, -f1))[0]
    return f1[k], ba[k], d[ends[k]]


def verify_parameters(validation):
    y, (p, j, _) = arrays(validation)
    choices = []
    for a in np.arange(0.05, 1.0, 0.05):
        a = round(float(a), 10)
        d = a * p + (1.0 - a) * j
        f1, ba, threshold = fit_threshold(y, d)
        area = auc(y, d, np.ones((1, len(y))))[0]
        choices.append((f1, ba, area, -abs(a - 0.5), a, threshold))
    alpha, joint = max(choices)[-2:]
    fitted = (fit_threshold(y, p)[2], fit_threshold(y, j)[2], joint)
    check(alpha == ALPHA and fitted == THRESHOLDS, "Validation parameters differ")


def pair_weights(rows):
    # Every pair inherits the multiplicity of its object in a bootstrap sample.
    ids, idx = np.unique([r["object_id"] for r in rows], return_inverse=True)
    n = len(ids)
    counts = np.array([np.bincount(draw, minlength=n) for draw in draws(n)])
    return counts[:, idx]


def recognition(y, d, threshold, w):
    pred = d <= threshold
    tp = w[:, y & pred].sum(1)
    fp = w[:, ~y & pred].sum(1)
    tn = w[:, ~y & ~pred].sum(1)
    fn = w[:, y & ~pred].sum(1)
    f1 = 2.0 * tp / (2 * tp + fp + fn)
    ba = 0.5 * (tp / (tp + fn) + tn / (tn + fp))
    return np.column_stack((f1, ba, auc(y, d, w)))


def taxonomy():
    rows = read("taxonomy_pairs.csv", 1299)
    check(len({r["pair_id"] for r in rows}) == len(rows), "Repeated pair ID")
    val = [r for r in rows if r["split"] == "Validation"]
    test = [r for r in rows if r["split"] == "Test"]
    check((len(val), len(test)) == (648, 651), "Incorrect split sizes")
    v, t = balanced(val, 42), balanced(test, 43)
    check((len(v), len(t)) == (360, 362), "Incorrect balanced subset sizes")
    verify_parameters(v)
    _, (p, j, combined) = arrays(rows)
    check(np.array_equal(combined, ALPHA * p + (1 - ALPHA) * j), "Distance mismatch")
    for m, d, tau in zip(RULES, (p, j, combined), THRESHOLDS):
        saved = [int(r[m.lower() + "_decision"]) for r in rows]
        check(np.array_equal(saved, d <= tau), f"{m} decisions differ")

    different = [r for r in test if r["same_mode"] == "0"]
    _, d = arrays(different)
    errors = d <= np.array(THRESHOLDS)[:, None]
    w = pair_weights(different)
    table = []
    for m, err in zip(RULES, errors):
        cr, change = "", "N/A"
        if m != "Combined":
            corrected = (err & ~errors[2]).sum()
            introduced = (~err & errors[2]).sum()
            cr = f"{corrected}/{introduced}"
            delta = (w[:, err].sum(1) - w[:, errors[2]].sum(1)) / w.sum(1)
            change = interval(100 * (err.mean() - errors[2].mean()), 100 * delta)
        table.append([m, f"{err.sum()} ({100 * err.mean():.2f})", cr, change])
    display(f"Table 1. False merges on {len(different)} different-mode pairs",
            ["Decision rule", "Errors (%)", "C/R", "Reduction in pp (95% CI)"], table)

    y, distances = arrays(t)
    # The first row gives unweighted estimates. Subsequent rows are paired draws.
    weights = np.vstack((np.ones(len(t)), pair_weights(t)))
    results = []
    for d, tau in zip(distances, THRESHOLDS):
        results.append(np.vstack([recognition(y, d, tau, part)
                                  for part in np.array_split(weights, 20)]))
    names = ("F1", "BA", "AUROC")
    display("Table 2. Same-mode recognition on the balanced test subset",
            ["Decision rule", *names],
            [[m, *(f"{v:.4f}" for v in a[0])] for m, a in zip(RULES, results)])
    comparisons = []
    for m, baseline in zip(RULES[:2], results[:2]):
        diff = 100 * (results[2] - baseline)
        comparisons.append([f"Combined - {m}", *(interval(x[0], x[1:]) for x in diff.T)])
    display("Section 4.3. Differences in pp (95% CI)", ["Comparison", *names], comparisons)


def outcomes(rows, key, methods, n):
    """Return one object-by-outcome array per method in the same object order."""
    groups = defaultdict(dict)
    objects = sorted({r["object_id"] for r in rows})
    check(len(objects) == n and len(rows) == n * 3 * len(methods), f"Invalid {key} panel")
    for r in rows:
        group = groups[r[key], r["object_id"]]
        rank = int(r["rank"])
        check(rank not in group and r["hold_success"] in ("0", "1"), "Invalid slot")
        group[rank] = r
    result = {}
    for method in methods:
        a = []
        for obj in objects:
            group = groups[method, obj]
            check(set(group) == {1, 2, 3}, "Missing rank")
            check(len({r["candidate_id"] for r in group.values()}) == 3, "Repeated rank ID")
            a.append([int(group[i]["hold_success"]) for i in (1, 2, 3)])
        a = np.array(a)
        result[method] = np.column_stack((a.mean(1), a[:, 0], a.any(1)))
    return result


def comparison(x, y, indices):
    delta = x - y
    return interval(100 * delta.mean(), 100 * (x[indices].mean(1) - y[indices].mean(1)))


def selectors():
    rows = read("selector_results.csv", 1560)
    results = outcomes(rows, "selector", SELECTORS, 130)
    shared = {}
    for r in rows:
        value = (r["object_id"], r["hold_success"])
        check(shared.setdefault(r["candidate_id"], value) == value, "Shared outcome mismatch")
        for k in ("combined_diversity", "contact_overlap"):
            check(bool(r[k]) == (r["rank"] == "1"), "Expected one group mean at rank 1")
    check(len(shared) == 738, "Incorrect number of shared candidates")
    table = []
    for m, x in results.items():
        first = [r for r in rows if r["selector"] == m and r["rank"] == "1"]
        means = [np.mean([float(r[k]) for r in first])
                 for k in ("combined_diversity", "contact_overlap")]
        table.append(["Score only" if m == "Score" else "+ " + m,
                      f"{100*x[:, 0].mean():.2f}", f"{100*x[:, 2].mean():.2f}",
                      *(f"{v:.4f}" for v in means)])
    display("Table 3. Candidate selection from a fixed pool",
            ["Selector", "Stable (%)", "Set (%)", "Combined diversity", "Contact overlap"], table)
    idx = draws(130)
    contrasts = [(m, "Score") for m in SELECTORS[1:]] + [("Combined", m) for m in RULES[:2]]
    display("Section 4.4. Candidate-set success differences in pp (95% CI)",
            ["Comparison", "Candidate set"],
            [[f"{a} - {b}", comparison(results[a][:, 2], results[b][:, 2], idx)]
             for a, b in contrasts])


def fraction(count, n):
    return f"{count}/{n} ({100 * count / n:.2f}%)"


def pipelines():
    rows = read("pipeline_results.csv", 1170)
    results = outcomes(rows, "pipeline", PIPELINES, 130)
    check(len({r["candidate_id"] for r in rows}) == len(rows), "Duplicate pipeline ID")
    table = []
    for m, x in results.items():
        subset = [r for r in rows if r["pipeline"] == m]
        pen = np.array([float(r["peak_penetration_mm"]) for r in subset])
        groups = np.array([int(r["initial_contact_groups"]) for r in subset])
        ok = np.array([int(r["hold_success"]) for r in subset], dtype=bool)
        check(np.isfinite(pen).all() and (pen >= 0).all(), "Invalid penetration")
        check((pen[ok] <= PENETRATION_MM).all() and (groups[ok] >= 2).all(), "Invalid success")
        table.append(["PaCS (Proposed)" if m == "PaCS-Grasp" else m,
                      fraction((pen > PENETRATION_MM).sum(), len(pen)), f"{groups.mean():.3f}",
                      fraction(ok.sum(), len(ok)), fraction(int(x[:, 1].sum()), len(x)),
                      fraction(int(x[:, 2].sum()), len(x))])
    display("Table 4. Grasp stability of the three complete pipelines",
            ["Pipeline", "Peak > 10 mm", "Mean groups", *OUTCOMES], table)
    idx = draws(130)
    changes = []
    for m, k in [("Skeleton", 0), ("Skeleton", 1), ("Skeleton", 2), ("Contact", 2)]:
        changes.append([f"PaCS - {m}", OUTCOMES[k],
                        comparison(results["PaCS-Grasp"][:, k], results[m][:, k], idx)])
    display("Section 4.5. Differences in pp (95% CI)", ["Comparison", "Outcome", "Change"], changes)
    return {(r["object_id"], r["rank"]): r["candidate_id"]
            for r in rows if r["pipeline"] == "PaCS-Grasp"}


def ablation(paired_ids):
    rows = read("ablation_results.csv", 1602)
    results, samples = {}, {}
    for panel, n in zip(PANELS, (130, 48)):
        part = [r for r in rows if r["panel"] == panel]
        ids = {(r["object_id"], r["rank"]): r["candidate_id"] for r in part}
        check(len(set(ids.values())) == 3*n, "Repeated candidate across object ranks")
        check(all(ids[r["object_id"], r["rank"]] == r["candidate_id"] for r in part),
              "A/B/C identity mismatch")
        if panel == "Test":
            check(ids == paired_ids, "Test candidates differ from PaCS-Grasp")
        results[panel] = outcomes(part, "condition", ARMS, n)
        samples[panel] = draws(n)

    names = ["A. No predicted contact guidance", "B. Anonymous", "C. Six-channel"]
    assignment = ["No contact targets assigned", "Geometry alone", "Geometry and finger/palm identity"]
    table = []
    for arm, name, rule in zip(ARMS, names, assignment):
        rates = [results[p][arm][:, k].mean() for k in range(3) for p in PANELS]
        table.append([name, rule, *(f"{100*v:.2f}%" for v in rates)])
    display("Table 5. Contact guidance after a shared initial hand fit",
            ["Condition", "Hand-region assignment", "Stable Test", "Stable Val", "Top-1 Test",
             "Top-1 Val", "Set Test", "Set Val"], table)

    table, planned = [], {}
    for a, b in [("C", "B"), ("C", "A"), ("B", "A")]:
        for panel in PANELS:
            row = [f"{a} - {b}", panel]
            for k in range(3):
                delta = results[panel][a][:, k] - results[panel][b][:, k]
                boot = 100 * delta[samples[panel]].mean(1)
                row.append(interval(100 * delta.mean(), boot))
                if panel == "Validation" and k == 2 and (a, b) in (("B", "A"), ("C", "B")):
                    planned[row[0]] = interval(100 * delta.mean(), boot, adjusted=True)
            table.append(row)
    display("Table 6. Paired differences in pp (pointwise 95% CI)",
            ["Comparison", "Panel", *OUTCOMES], table)
    display("Section 4.6.3. Validation candidate-set differences in pp (Bonferroni 97.5% CI)",
            ["Comparison", "Candidate set"], [[k, planned[k]] for k in ("B - A", "C - B")])


if __name__ == "__main__":
    taxonomy()
    selectors()
    ablation(pipelines())
