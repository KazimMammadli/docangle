# 6. Results

All numbers in this chapter come from the protocol of [chapter 4](04-evaluation-protocol.md) and from the version named in each heading; the raw result files are in [`reports/`](../reports/) and the day-by-day derivations in the [lab notebook](../reports/FINAL_REPORT.md) (section numbers are given as §N). Simulated photographs unless stated. The comparison with *other open-source tools* is chapter 5; this chapter is about docangle itself.

## 6.1 Quadrant accuracy and review behaviour (code after v4.5, 3600 + 2700 simulated cases)

Pages turned by any angle in [-180°, 180°], three degradation levels (`reports/bench_final_2026_12.json`, tables in `reports/FINAL_TABLES_2026_12.md`; the pools az and invoices were run on the laptop, the other five on a Kaggle CPU, several processes at once, so its times are not used). The cases are the same as in the v4.4 run (`reports/bench_final_v4_4.json`), but the fine angle is now scored against the angle of the *text*: 562 source pages that are themselves tilted have a measured skew, and 192 cases of curved pages count for flips and review only (§4.5 of [chapter 4](04-evaluation-protocol.md)). "Known-bad source page" is the one RVL-CDIP invoice that is itself sideways in its source; its correct predictions count as flips against the raw label.

| pool group | cases | flips % (case-level 95 % interval) | flips without the known-bad page | accepted flips | ≤ 1° % | ≤ 0.5° % | sent to review % |
|---|---|---|---|---|---|---|---|
| primary pools (az, invoices, tobacco_cert, rvl_heldout) | 3600 | **0.36** [0.21, 0.62] | 0.11 | 10 (9 on the known-bad page: **1 real**) | 98.1 | 93.9 | 0.4 |
| ... of which `az` (exact ground truth) | 900 | **0.00** [0.00, 0.43] | 0.00 | 0 | 100.0 | 100.0 | 0.1 |
| external pools (FUNSD, DocLayNet, CORD) | 2700 | **0.22** [0.10, 0.48] | 0.22 | 1 | 91.4 | 83.2 | 1.0 |
| ... `ext_funsd` (scanned forms) | 900 | 0.00 [0.00, 0.43] | 0.00 | 0 | 97.9 | 93.3 | 0.1 |
| ... `ext_doclaynet` (report and manual pages) | 900 | 0.67 [0.31, 1.45] | 0.67 | 1 | 99.3 | 99.2 | 1.3 |
| ... `ext_cord` (receipts photographed by phone) | 900 | 0.00 [0.00, 0.43] | 0.00 | 0 | 73.4 | 50.1 | 1.4 |

**Against v4.5 on the same cases and the same truth** (without the known-bad page):

| | flips | accepted flips | accepted errors of 5-45° | sent to review % | ≤ 1° % | ≤ 0.5° % |
|---|---|---|---|---|---|---|
| v4.5 | 64 | 6 | 6 | 2.27 | 94.5 | 88.5 |
| the changes to the pipeline, classifier v4, no closer look | 29 | 4 | 3 | 2.02 | 95.2 | 89.4 |
| ... and the closer look of PP-LCNet | 21 | 2 | 3 | 1.43 | 95.3 | 89.5 |
| now: classifier v5, closer look of both, review below 0.95 | **10** | 2 | 3 | **0.67** | 95.5 | 89.6 |

The last step corrected 15 flips and caused 4 (exact sign test over cases p = 0.02). It was chosen among six variants on these cases and on those of the next row, so it was checked again on cases and pages not used for the choice (`reports/orient_v5_2026_12.txt`):

| other cases | cases | flips before / now | accepted | sent to review % |
|---|---|---|---|---|
| the pools without `az`, `invoices` and `tobacco_cert`, other seeds | 3600 | 14 / 15 | 4 / 4 | 2.39 / 1.06 |
| run after the choice: 600 new `rvl_heldout` pages, 300 new DocLayNet pages, CORD and DocLayNet in new renderings | 4500 | 35 / **13** | 10 / 4 | 2.40 / 1.38 |

"Before" is the classifier v4 with PP-LCNet's closer look. The gain in flips is therefore clear on two of the three sets and absent on the third; only 44 to 58 % of the reviews remain on all of them. The new DocLayNet pages had a part in choosing the training epoch, no more.

Hand-held mode, measured with v4.4 and not repeated (`quad_tilt`, a quadrant plus up to ±25°, 2400 primary-pool cases): flips 0.42 % [0.23, 0.77] (case-level interval), 6 accepted, ≤ 1° 95.5 %, review 1.2 % (`reports/FINAL_TABLES_v4_4_quadtilt.md`; the v4.3.0 code gave 0.46 %).

**Page-level honesty.** The 3600 cases are rotations of 659 distinct pages and the flips sit on very few of them (here 13 flips on 4 pages, 4 on 3 pages without the sideways source page: `reports/page_interval_2026_12.txt`). The honest interval for the primary-pool flip rate is therefore the page-cluster one, not the case-level interval above (§4.1): **0.36 % [0.03, 0.94]** with 10 000 resamples of whole pages, and 0.11 % [0.00, 0.27] without the sideways source page (`python -m bench.page_interval`). The pages that flip are hard in recognisable ways: black halftone bands, near-empty pages, logo-dominated pages and, before the Fourier tilt, number tables whose long segments mislead a line detector (§6).

**Where it is weakest.** DocLayNet's title and figure pages flip in 0.7 % of cases (6 of 900 on 4 pages, 1 accepted); one of them, a cover with little more than a logo, is wrong at every level and close to the review limit. A cheque with a dense printed pattern (`certified_invoice_019`) is wrong in 2 of 9 cases and accepted once. Receipts photographed by phone no longer flip here (0 of 900), but their fine angle is the least certain. For such material raise `review_confidence`: at 0.98 the external pools send 8.0 % of pages to review and accept no flip in 2700.

## 6.2 The review threshold

Confidence is the posterior of the chosen quadrant, and the rule is one threshold on it (chapter 2.8). On the 6291 cases of 6.1 without the sideways page:

| `review_confidence` | primary pools: review % / accepted flips | external pools: review % / accepted flips |
|---|---|---|
| 0.90 (default up to v4.5) | 0.3 / 2 | 0.6 / 4 |
| 0.95 (default) | 0.4 / 1 | 1.0 / 1 |
| 0.98 | 3.8 / 0 | 8.0 / 0 |

The default moved from 0.90 to 0.95 together with the classifier v5: with both classifiers reading the parts, fewer pages are unsure, and at 0.90 the few mistakes left would more often be accepted (6 against 2 before). 0.95 was chosen on these cases and checked on the 4500 others of 6.1. Before that, 0.90 had been chosen on an earlier run of the same cases (v4.3: 1.1 / 0 and 3.8 / 6 at 0.90). The sideways source page (`certified_invoice_030`) adds 9 accepted flips to the full benchmark, which are correct predictions. The rule replaced one that added a line-count term and let every page with 80 or more lines skip review; on out-of-domain pages the new rule accepts 6 flips where the old accepted 10, with 3.8 % review instead of 9.7 %. On the primary pools the gain is small and not proven (a hand-held check showed no change). A learned review score (logistic regression on nine features) cut the accepted flips from 13 to 3 at the old rule's review rate in page-grouped cross-validation (`reports/calibrate_e2.txt`); it was not adopted because the parameter-free rule needs no fitting, and the two were not compared at an equal review rate. The threshold was fitted on the same cases that appear in one table; independent checks are in the next sections (§11).

## 6.3 Fine angle

* **Against the angle of the text**, ≤ 1° in az 100.0, ext_doclaynet 99.3, ext_funsd 97.9, invoices 97.7, rvl_heldout 97.3, tobacco_cert 97.2 and ext_cord 73.4 % of the cases; ≤ 0.5° in 91.1-100.0 %, ext_cord 50.1 % (`reports/FINAL_TABLES_2026_12.md`, all levels of each pool). Until v4.5 this book scored against the *applied* rotation, which called some right answers wrong (scans that are 0.3-1° off, two pages that are 5-7° off) and hid wrong ones: the receipts of CORD fell from 88.2 % to 71.4 % with the same v4.4 answers. Their own angle is only known to about 0.5°, and in some of these photographs the Fourier tilt follows the edge of the paper or the picture instead of the text.
* **Fourier against Hough** (§10, same cases, paired): ≤ 1° rose from 90.2 % to 93.8 % and errors > 5° fell from 95 to 51 in 2800 cases; the Fourier estimate was better by more than 0.25° in 668 cases and worse in 117; the analysis got 7-8 ms faster.
* **DISE-2021** (an independent public skew data set; 600 of its pages with skew up to ±45°; `reports/dise_eval_v4_3.txt`): median error 0.07°, ≤ 1° in 94.3 %, errors > 5° in 34 pages, all of them wrong quadrants; the predecessor C8+L reached 84.0 % and 70 errors.
* **Textbook deskew** (`cv2.minAreaRect`, as in tutorials) reaches 83.5 % within 1° on clean simulated scans, 11 % on simulated hard photos, and 12 % with a median error of 4.4° on real SmartDoc frames; it cannot tell 0° from 90°, 180° or 270° at all (§19).

## 6.4 Real camera footage: SmartDoc 2015 (§14, §22)

150 clips of 30 English documents filmed on 5 backgrounds (926 frames, every 25th of each clip); ground truth from the four page corners, so the angle is that of the page edges (perspective can move it by 1-2° from the text lines).

| 926 frames | median error | ≤ 1° | flips | review | accepted flips |
|---|---|---|---|---|---|
| whole frame (the page covers a median 12 % of the frame), docangle | **0.43°** | **73.8 %** | **2.7 %** | **9.0 %** | **1** |
| whole frame, classifier v4 (closer look of PP-LCNet only, review below 0.90) | 0.44° | 73.2 % | 2.9 % | 11.2 % | 1 |
| whole frame, v4, `close_up_weight=0` | 0.44° | 72.8 % | 4.4 % | 12.3 % | 0 |
| whole frame, v4, `doc_crop=False` | 1.36° | 43.2 % | 4.9 % | 19.8 % | 4 |
| whole frame, v4.5 | 1.37° | 42.9 % | 6.4 % | 23.9 % | 1 |
| page cut out with the true corners (a perfect detector) | 0.40° | 75.9 % | 0.6 % | 4.9 % | 0 |
| ... same, classifier v4 | 0.40° | 75.9 % | 1.4 % | 5.7 % | 1 |
| ... same, v4.1 Hough fine tilt | 0.72° | 61.0 % | 2.9 % | 13.7 % | 2 |
| ... same, predecessor C8+L | 0.80° | 57.2 % | 7.9 % | 0 % | 73 |

(1) Measured with v4.4: on a real camera the Fourier tilt is better than Hough only when the page is cut out (420 cases, `reports/benchmark/RESULTS.md`: within 1° 76.7 % against 64.8 %, error above 5° 4.8 % against 11.9 %); on the whole frame the within-1° rate and the median error reverse (46.4 % against 56.4 %; 1.19° against 0.77°) while the share of errors above 5° stays lower for Fourier (15.2 % against 18.6 %). On simulated photos the Fourier tilt was better (paragraph above). (2) With the same angles the new review rule reviewed 6.7 % of the cut-out frames and 23.9 % of the whole frames against 12.2 % and 33.0 % for the old rule, and accepted 1 flip against 2 and 17 (`reports/smartdoc_eval_crop.txt` and `reports/smartdoc_eval.txt`; both taken before the v4.3.1 line-count fix, the angles of the old and the new rule are identical in them). (3) docangle's flips are almost all caught by review; the predecessor's never. (4) A page that lies small on a desk costs accuracy; the document finder recovers about 90 % of the within-1° gain a perfect finder would give, but only a little more than half of the reduction in flips. Its parameters were chosen on the documents with an even number; on the others the share within 1° rises from 44.3 to 73.5 % and the flips fall from 5.4 to 3.9 %. (5) v4.4 with `doc_crop=True` had 3.9 % flips and 13.5 % review. The new regressor rule (section 2.7) gives up five of these frames, all reviewed, for the large gain on document pages.

On 1000 other frames of the same clips, run after the classifier had been chosen, the flips fell from 33 to 21 (whole frame; reviews 11.5 to 8.5 %, accepted 0 and 2) and stayed at 8 on the cut-out page (reviews 6.2 to 4.9 %, none accepted; `reports/orient_v5_2026_12.txt`). The rows marked v4 were measured before the classifier v5 on the same frames.

The rows of docangle are measured with the current code (`reports/smartdoc_eval_2026_12.txt`, `reports/smartdoc_eval_crop_2026_12.txt`), v4.5 on the same frames. The Hough and predecessor rows are the old measurements.

Caveat: 30 English documents at low resolution (the long side of the page is a median 597 px, 5th to 95th percentile 453 to 781, in the frames used: `reports/smartdoc_page_size.txt`); page-edge ground truth.

## 6.5 Which parts are needed (ablation, §15)

The stages listed in the table were removed or reduced in turn, offline, from a per-view dump of 6300 cases (the flip counts below are over the 5603 cases outside the ±45° ambiguity zone, 1357 pages; `reports/ablation_dev.txt`), with paired page-cluster intervals and at the default's review rate:

| variant | flips | accepted flips (equal review rate) | verdict |
|---|---|---|---|
| default | 51 | 5 | |
| PP-LCNet alone | 445 | 364 | far worse: needs the own classifier |
| own classifier alone | 54 | 12 (+7, interval +1..+15) | PP-LCNet is not redundant |
| 12 views instead of 6 | 46 | 4 | no gain for +25 ms |
| own classifier, 1 view | 47 | 4 | non-inferior (a speed option) |
| PP-LCNet, 2 views | 50 | 5 | non-inferior (a speed option) |
| regressor override off | 25 | 5 | neutral for accepted flips (kept) |

The ablation was run on the v4.3 pipeline, with the classifier v4. It showed that the regressor made the shown angle worse on document pages and better on camera frames; since then it overrides only when it sees another page axis (section 2.7). On cases not used to choose that rule: 2700 page renderings 23 flips (always overriding 50, no regressor 20), 506 camera frames 24 (22 and 35).

## 6.6 Multi-page consensus (opt-in, §13)

On 1000 pages in 100+ jobs (pseudo-jobs of independent pages overstate the benefit; the five real documents had nothing to repair): when all pages of a job share one orientation, flips fall from 6 to 2, accepted flips from 3 to 0 and reviews from 23 to 6; with one odd page in ten, all 90 odd pages are sent to review and 3 of 90 correct odd pages are turned wrong by the job, none of them accepted. Meant for scan jobs, not for unrelated photos (not measured on them).

## 6.7 Predecessor

For reference, the earlier predecessor C8+L (Hough fine tilt, PP-LCNet, regressor, two passes, no review) on the same 3600 primary-pool cases flipped 4.50 % (162 accepted, since it never asks for review) against docangle's 0.58 % (0 real accepted); on the three external pools 16.1 % (FUNSD 1.7, DocLayNet 5.2, CORD 41.3) against 1.9 % (v4.4; the C8+L row is from the v4.1 run on the same cases). It is not an open-source tool you can install, so it appears here only as the starting point.
