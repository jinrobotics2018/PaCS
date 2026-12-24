# Analyzing and Exploiting the Complementarity of Contact and Hand Skeleton Representations for Dexterous Grasp Generation

## Repository contents

- [Data](data/) — four CSV files with the records for Tables 1–6.
- [Code](code/reproduce_tables.py) — Python script for reproducing the tables and confidence intervals.
- [Demo video](video/PaCS_Demo.mp4) — PaCS-Grasp workflow and example grasps. The video is stored with Git LFS.

## Reproduce Tables 1–6

Run the following command from the repository root.

```bash
python code/reproduce_tables.py
```

The script prints the six tables and the accompanying paired confidence intervals. It reads only the four CSV files in `data/`. No network connection, raw datasets, model weights or simulator are required.

Tested with CPython 3.12.3 and NumPy 1.26.4, and with CPython 3.9.23 and NumPy 1.23.5. NumPy is the only external dependency. For the first environment, install it with `python -m pip install numpy==1.26.4`.

| CSV | Tables | Rows | Unit of observation |
|---|---|---:|---|
| [`taxonomy_pairs.csv`](data/taxonomy_pairs.csv) | 1–2 | 1,299 | One unordered, within-object grasp pair |
| [`selector_results.csv`](data/selector_results.csv) | 3 | 1,560 | One selection slot, including candidates shared across selectors |
| [`pipeline_results.csv`](data/pipeline_results.csv) | 4 | 1,170 | One candidate evaluated by a complete pipeline |
| [`ablation_results.csv`](data/ablation_results.csv) | 5–6 | 1,602 | One candidate evaluated under one guidance condition |

## Fields and metrics

Read identifiers as strings. `object_id` identifies a HOGraspNet object in Tables 1–2 and an OakInk-derived object in Tables 3–6. These are separate ID systems. Pair and candidate IDs are release-specific identifiers.

### Tables 1–2 · Taxonomy

- `pair_id` uniquely identifies a pair and preserves the original enumeration order. `split` is Validation (648 pairs, trial 1) or Test (651 pairs, trial 0). Object identities overlap across splits.
- `same_mode` is 1 for matching taxonomy labels and 0 for different labels. `balanced_subset` is 1 for pairs selected for balanced recognition and 0 otherwise.
- All distances are dimensionless. `contact_distance` is one minus Jaccard similarity of annotated binary contact on 778 hand vertices. `skeleton_distance` is the mean Euclidean distance between corresponding object-frame joints divided by the scaled object's bounding-box diagonal and clipped to [0, 1]. `combined_distance` uses contact weight 0.55 and skeleton weight `1.0 - 0.55`.
- `contact_decision`, `skeleton_decision` and `combined_decision` are 1 for predicted same mode (distance at or below threshold) and 0 otherwise. The respective thresholds are `0.384`, `0.34250064499276567` and `0.3087385934541217`.

The script reconstructs both balanced samples with Python's `random.Random` (Validation seed 42, Test seed 43). In sorted object order, take the minimum of the two class counts and 200 per class. Process same-mode pairs first. Sample without replacement only when a class exceeds this count. The script checks the resulting membership against the CSV.

The balanced validation sample (360 pairs, 20 objects) determines the parameters. For each rule, maximize same-mode F1 over distinct observed distances, breaking ties by higher balanced accuracy (BA), then smaller threshold. For the combined rule, compare contact weights 0.05 through 0.95 in steps of 0.05 by F1, BA, AUROC, proximity to 0.5, then larger weight. The script verifies the selected values and fixes them for testing.

**Table 1** uses all 465 different-mode test pairs from 29 objects. A false merge is a same-mode decision. C/R counts false merges corrected/introduced by Combined relative to the single rule. Reduction equals the single-rule error rate minus the combined error rate.

**Table 2** uses 362 balanced test pairs from 21 objects, 181 per class. Same mode is positive. BA averages sensitivity and specificity. AUROC uses negative continuous distance as the score and gives half credit to tied scores.

### Tables 3–6 · Shared outcome fields

- `candidate_id` identifies a selected prediction. `rank` is its selection order (1–3), fixed before physical evaluation.
- `hold_success` is the recorded binary final-hold outcome. A 1 requires all 500 steps at 1 ms without drop or slip, at least four initial simulator contact records within 3 mm across at least two anatomical groups, and peak penetration at most 10 mm. A 0 denotes failure, including early termination.
- Stable candidate rate averages all three outcomes per object. Top-1 success uses rank 1. Candidate-set success counts objects with at least one successful candidate. Each object has equal weight. The script aggregates recorded outcomes. The reduced records do not contain simulation trajectories.

**Table 3.** `selector` is Score (score only), Contact, Skeleton or Combined (score plus the indicated diversity term). The 130 objects contribute 390 slots per selector and 738 distinct candidates overall. Shared IDs carry the same outcome. `combined_diversity` and `contact_overlap` are dimensionless means over the three unordered candidate pairs for each object and selector. They use the combined prediction distance in Eq. (9) and contact Jaccard similarity, respectively. Only rank 1 stores these group means. Blank cells at ranks 2 and 3 are intentional. Each mean enters the table once.

**Table 4.** `pipeline` is Contact, Skeleton or PaCS-Grasp (PaCS in the paper), each with 390 candidates from 130 objects. `peak_penetration_mm` is the maximum hand–object penetration at reset or during any executed final-hold step, including early-ended holds. Count values strictly greater than 10 mm. `initial_contact_groups` counts distinct anatomical groups at reset. Average it over all candidates, including failures.

**Tables 5–6.** `panel` is Test (130 objects, 1,170 rows) or Validation (48 objects, 432 rows). `condition` is A (no predicted contact guidance), B (anonymous contact geometry) or C (six-channel contact with finger/palm identity). Each object and rank shares one candidate and initial fit across A/B/C. B and C share predicted locations and weights. Test IDs link to the corresponding Table 4 PaCS predictions. The controlled ablation evaluates separate realizations, so hold outcomes can differ from Table 4. Table 6 subtracts the second condition from the first.

## Confidence intervals

Use 10,000 paired object-bootstrap draws with replacement. Sort object IDs lexicographically and initialize NumPy's `default_rng(42)` for each analysis or panel. Each draw samples as many objects as the panel contains. All methods share the same indices. Keep all eligible pairs or all three ranks for every sampled object, including repeated draws. Taxonomy metrics pool pairs weighted by object multiplicity. Estimates use the original samples. Differences are in percentage points (pp).

Pointwise 95% intervals use the 2.5th and 97.5th percentiles with linear interpolation. Table 6 reports these intervals for both panels. Section 4.6.3 additionally uses Bonferroni-adjusted 97.5% intervals (1.25th and 98.75th percentiles) for validation candidate-set success only, B minus A and C minus B. Test contrasts are exploratory. These intervals reflect object sampling with fixed models.

## Original datasets

- [OakInk](https://oakink.net/)
- [HOGraspNet](https://hograspnet2024.github.io/)
