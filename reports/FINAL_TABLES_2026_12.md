Source: `reports/bench_final_2026_12.json` — commit `cb242a6`, AMD Ryzen 9 5980HX with Radeon Graphics, 16 cores, opencv 4.14.0, onnxruntime 1.31.0, python 3.14.6.

Simulated photographs of known pages at uniformly random angles in [-180°, 180°]; flip = error > 45°. 'accepted' = the page was NOT sent to review.

### Primary pools (az, invoices, tobacco_cert, rvl_heldout) — scan

| candidate | cases | flips % [95% CI] | flips excl. known-bad source page | accepted flips (conf ≥ review thr.) % | ≤1° % | ≤0.5° % | needs_review % | mean ms (analyse) |
|---|---|---|---|---|---|---|---|---|
| docangle | 1200 | 0.33 [0.13–0.85] | 0.08 [0.01–0.47] | 0.25 (3) | 99.3 | 97.2 | 0.4 | 166 |

### Primary pools (az, invoices, tobacco_cert, rvl_heldout) — photo_easy

| candidate | cases | flips % [95% CI] | flips excl. known-bad source page | accepted flips (conf ≥ review thr.) % | ≤1° % | ≤0.5° % | needs_review % | mean ms (analyse) |
|---|---|---|---|---|---|---|---|---|
| docangle | 1200 | 0.33 [0.13–0.85] | 0.08 [0.01–0.47] | 0.25 (3) | 97.7 | 93.3 | 0.5 | 150 |

### Primary pools (az, invoices, tobacco_cert, rvl_heldout) — photo_hard

| candidate | cases | flips % [95% CI] | flips excl. known-bad source page | accepted flips (conf ≥ review thr.) % | ≤1° % | ≤0.5° % | needs_review % | mean ms (analyse) |
|---|---|---|---|---|---|---|---|---|
| docangle | 1200 | 0.42 [0.18–0.97] | 0.17 [0.05–0.61] | 0.33 (4) | 97.1 | 91.2 | 0.4 | 144 |

### Primary pools — all levels

| candidate | cases | flips % [95% CI] | flips excl. known-bad source page | accepted flips (conf ≥ review thr.) % | ≤1° % | ≤0.5° % | needs_review % | mean ms (analyse) |
|---|---|---|---|---|---|---|---|---|
| docangle | 3600 | 0.36 [0.21–0.62] | 0.11 [0.04–0.29] | 0.28 (10) | 98.1 | 93.9 | 0.4 | 153 |

### External held-out pools (FUNSD scans, DocLayNet pages, CORD receipt photos) — all levels

| candidate | cases | flips % [95% CI] | flips excl. known-bad source page | accepted flips (conf ≥ review thr.) % | ≤1° % | ≤0.5° % | needs_review % | mean ms (analyse) |
|---|---|---|---|---|---|---|---|---|
| docangle | 2700 | 0.22 [0.10–0.48] | 0.22 [0.10–0.48] | 0.04 (1) | 91.4 | 83.2 | 1.0 | 244 |

### az — all levels

| candidate | cases | flips % [95% CI] | flips excl. known-bad source page | accepted flips (conf ≥ review thr.) % | ≤1° % | ≤0.5° % | needs_review % | mean ms (analyse) |
|---|---|---|---|---|---|---|---|---|
| docangle | 900 | 0.00 [0.00–0.43] | 0.00 [0.00–0.43] | 0.00 (0) | 100.0 | 100.0 | 0.1 | 40 |

### invoices — all levels

| candidate | cases | flips % [95% CI] | flips excl. known-bad source page | accepted flips (conf ≥ review thr.) % | ≤1° % | ≤0.5° % | needs_review % | mean ms (analyse) |
|---|---|---|---|---|---|---|---|---|
| docangle | 900 | 1.22 [0.68–2.18] | 0.22 [0.06–0.81] | 1.11 (10) | 97.7 | 92.7 | 0.7 | 43 |

### tobacco_cert — all levels

| candidate | cases | flips % [95% CI] | flips excl. known-bad source page | accepted flips (conf ≥ review thr.) % | ≤1° % | ≤0.5° % | needs_review % | mean ms (analyse) |
|---|---|---|---|---|---|---|---|---|
| docangle | 900 | 0.00 [0.00–0.43] | 0.00 [0.00–0.43] | 0.00 (0) | 97.2 | 91.9 | 0.0 | 247 |

### rvl_heldout — all levels

| candidate | cases | flips % [95% CI] | flips excl. known-bad source page | accepted flips (conf ≥ review thr.) % | ≤1° % | ≤0.5° % | needs_review % | mean ms (analyse) |
|---|---|---|---|---|---|---|---|---|
| docangle | 900 | 0.22 [0.06–0.81] | 0.22 [0.06–0.81] | 0.00 (0) | 97.3 | 91.1 | 1.0 | 284 |

### ext_funsd — all levels

| candidate | cases | flips % [95% CI] | flips excl. known-bad source page | accepted flips (conf ≥ review thr.) % | ≤1° % | ≤0.5° % | needs_review % | mean ms (analyse) |
|---|---|---|---|---|---|---|---|---|
| docangle | 900 | 0.00 [0.00–0.43] | 0.00 [0.00–0.43] | 0.00 (0) | 97.9 | 93.3 | 0.1 | 195 |

### ext_doclaynet — all levels

| candidate | cases | flips % [95% CI] | flips excl. known-bad source page | accepted flips (conf ≥ review thr.) % | ≤1° % | ≤0.5° % | needs_review % | mean ms (analyse) |
|---|---|---|---|---|---|---|---|---|
| docangle | 900 | 0.67 [0.31–1.45] | 0.67 [0.31–1.45] | 0.11 (1) | 99.3 | 99.2 | 1.3 | 216 |

### ext_cord — all levels

| candidate | cases | flips % [95% CI] | flips excl. known-bad source page | accepted flips (conf ≥ review thr.) % | ≤1° % | ≤0.5° % | needs_review % | mean ms (analyse) |
|---|---|---|---|---|---|---|---|---|
| docangle | 900 | 0.00 [0.00–0.43] | 0.00 [0.00–0.43] | 0.00 (0) | 73.4 | 50.1 | 1.4 | 322 |

### Per cell

| pool | level | candidate | cases (unique pages) | median ° | ≤1° % [95% CI] | flips % [95% CI] | review % | accepted flips % | ms |
|---|---|---|---|---|---|---|---|---|---|
| az | scan | docangle | 300 (100) | 0.01 | 100.0 [98.7–100.0] | 0.0 [0.0–1.3] | 0.0 | 0.0 | 40 |
| az | photo_easy | docangle | 300 (100) | 0.01 | 100.0 [98.7–100.0] | 0.0 [0.0–1.3] | 0.0 | 0.0 | 40 |
| az | photo_hard | docangle | 300 (100) | 0.01 | 100.0 [98.7–100.0] | 0.0 [0.0–1.3] | 0.3 | 0.0 | 40 |
| invoices | scan | docangle | 300 (100) | 0.12 | 98.3 [96.2–99.3] | 1.0 [0.3–2.9] | 0.7 | 1.0 | 39 |
| invoices | photo_easy | docangle | 300 (100) | 0.11 | 97.7 [95.3–98.9] | 1.0 [0.3–2.9] | 0.7 | 1.0 | 44 |
| invoices | photo_hard | docangle | 300 (100) | 0.11 | 97.0 [94.4–98.4] | 1.7 [0.7–3.8] | 0.7 | 1.3 | 46 |
| tobacco_cert | scan | docangle | 300 (159) | 0.09 | 100.0 [98.7–100.0] | 0.0 [0.0–1.3] | 0.0 | 0.0 | 280 |
| tobacco_cert | photo_easy | docangle | 300 (159) | 0.09 | 95.7 [92.7–97.5] | 0.0 [0.0–1.3] | 0.0 | 0.0 | 242 |
| tobacco_cert | photo_hard | docangle | 300 (159) | 0.11 | 96.0 [93.1–97.7] | 0.0 [0.0–1.3] | 0.0 | 0.0 | 219 |
| rvl_heldout | scan | docangle | 300 (300) | 0.08 | 99.0 [97.1–99.7] | 0.3 [0.1–1.9] | 1.0 | 0.0 | 304 |
| rvl_heldout | photo_easy | docangle | 300 (300) | 0.08 | 97.7 [95.2–98.9] | 0.3 [0.1–1.9] | 1.3 | 0.0 | 275 |
| rvl_heldout | photo_hard | docangle | 300 (300) | 0.10 | 95.3 [92.3–97.2] | 0.0 [0.0–1.3] | 0.7 | 0.0 | 273 |
| ext_funsd | scan | docangle | 300 (199) | 0.09 | 99.7 [98.1–99.9] | 0.0 [0.0–1.3] | 0.0 | 0.0 | 281 |
| ext_funsd | photo_easy | docangle | 300 (199) | 0.09 | 97.3 [94.8–98.6] | 0.0 [0.0–1.3] | 0.0 | 0.0 | 151 |
| ext_funsd | photo_hard | docangle | 300 (199) | 0.09 | 96.7 [94.0–98.2] | 0.0 [0.0–1.3] | 0.3 | 0.0 | 154 |
| ext_doclaynet | scan | docangle | 300 (300) | 0.01 | 99.7 [98.1–99.9] | 0.3 [0.1–1.9] | 1.0 | 0.0 | 307 |
| ext_doclaynet | photo_easy | docangle | 300 (300) | 0.01 | 99.7 [98.1–99.9] | 0.3 [0.1–1.9] | 1.3 | 0.0 | 185 |
| ext_doclaynet | photo_hard | docangle | 300 (300) | 0.01 | 98.7 [96.6–99.5] | 1.3 [0.5–3.4] | 1.7 | 0.3 | 156 |
| ext_cord | scan | docangle | 300 (200) | 0.40 | 76.9 [71.1–81.8] | 0.0 [0.0–1.3] | 2.0 | 0.0 | 331 |
| ext_cord | photo_easy | docangle | 300 (200) | 0.53 | 72.7 [66.7–78.0] | 0.0 [0.0–1.3] | 1.0 | 0.0 | 299 |
| ext_cord | photo_hard | docangle | 300 (200) | 0.56 | 70.6 [64.5–76.0] | 0.0 [0.0–1.3] | 1.3 | 0.0 | 335 |
