# 11. Decision log

Every idea that was tried, how it was judged and what was decided. "Adopted" means it is in the default pipeline; "opt-in" means it exists behind a switch and is off by default; "rejected" means the code was removed or never merged. Evidence is a section of the [lab notebook](../reports/FINAL_REPORT.md) (§N) unless a file is named. All comparisons use the paired protocol of [chapter 4](04-evaluation-protocol.md). Versions are the package versions in [`CHANGELOG.md`](../CHANGELOG.md).

## 11.1 Quadrant decision

| idea | result | decision |
|---|---|---|
| PP-LCNet plus an own classifier, summed log-posteriors (v3/v4) | quadrant errors on 5603 non-ambiguous cases: PP-LCNet alone 382, own v4 alone 36, both 25 (§12) | **adopted** |
| the own classifier retrained with real phone photos (CORD train) and DocLayNet pages (v4) | CORD hard-photo flips 32.5 % to 4.5 %, accepted 14.9 % to 0 %; other pools unchanged (§8) | **adopted** |
| 12 views (PP-LCNet centre + full crops × 4 rotations, own × 4) instead of 6 | 46 against 51 flips, no gain for +25 ms (§8, §15) | rejected |
| the two classifiers run in parallel threads | same output, faster (the saving was not stored) | **adopted** |
| fit voter weights and temperature | log-loss 0.0170 to 0.0129, quadrant errors unchanged at 25 (§11) | rejected (weights stay at 1) |
| docTR page-orientation model as a third voter | alone 295 errors against 36 for the own classifier; fusing never reduces errors; +17 ms (§12) | rejected |
| EfficientNetV2 orientation model (Hugging Face, MIT) as a third voter | alone 47 errors in 447 cases against 2 for the own classifier and 0 for the pair; fusing at weight 0.25 raises errors 0 to 1; +191 ms (`reports/exp_duarte_voter.txt`; the tool alone is compared in [chapter 5](05-comparison.md)) | rejected |
| removing PP-LCNet | accepted flips +7 [+1, +15] at equal review rate; saves 3 ms (§15) | rejected |
| the 360° regressor fallback, always overriding | neutral for accepted flips; without it the displayed angle is better on the simulated pools (51 to 25 flips) and worse on whole SmartDoc frames (59 to 85) (§15) | replaced by the next row |
| **the regressor overrides only when it sees another page axis** (its tilt, refined by the line directions, at least 5° from the Fourier tilt modulo 90°) | the 5° were chosen on the main benchmark and 420 SmartDoc frames, then checked on others, flips with the rule / always overriding / no regressor: 2700 page renderings 23 / 50 / 20, 506 frames 24 / 22 / 35; which pages are reviewed is the same. Comparing the regressor's raw tilt instead was tried first and did little (43 on the pages): it is too coarse | **adopted** |
| **a small first vote** (2 + 1 views; the full 4 + 2 only below a posterior of 0.95) | 6300 cases, really run: flips 64 to 59 (5 corrected, none new), accepted flips 6 and 6, review 2.27 to 2.13 %; no angle changed on 420 SmartDoc frames; median 28.7 to 21.1 ms | **adopted** |
| **a closer look at the unclear pages**: PP-LCNet also reads four overlapping parts (60 % × 60 %) of the page | only below the first vote's 0.95; really run, with / without: main benchmark flips 21 / 29 (10 corrected, 2 new, p = 0.04), accepted 2 / 4, review 1.43 / 2.02 %; 2700 other renderings 14 / 23 (9 corrected, none new, p = 0.004), accepted 4 / 7; 926 whole SmartDoc frames 27 / 41, accepted 1 / 0; about 17 ms on one page in 20. Weights 0.5 to 2 all helped (`reports/voters_2026_12.txt`) | **adopted** (weight 1) |
| the same closer look by the own classifier v4, alone or in addition | alone fewer reviews but more accepted flips; in addition fewer reviews (1.43 to 0.81 %) but more accepted flips (2 to 5) and more flips on camera frames (27 to 34); it was never trained on parts of pages (`reports/voters_2026_12.txt`, `reports/orient_v5_2026_12.txt`) | not adopted for v4; adopted with v5 |
| **the own classifier trained again (v5)**: half of the samples are parts of pages, 7914 more DocLayNet pages, no page or document of an evaluation pool; **both classifiers take the closer look** | with the review limit of 0.95, now / before: main benchmark flips 10 / 21, accepted 2 / 2, review 0.67 / 1.43 %; 3600 other renderings 15 / 14, 4 / 4, 1.06 / 2.39 %; 4500 cases run after the choice 13 / 35, 4 / 10, 1.38 / 2.40 %; whole SmartDoc frames 25 / 27 and 21 / 33 (1000 other frames). Without the closer look v5 is no better than v4 (38 against 35 flips in 9891 cases). About 50 ms on one page in 20 (`reports/orient_v5_2026_12.txt`) | **adopted** |
| v4 trained further on the same data (v5_ft) | level with v5 over all tests; second on validation, and it inherits v4's near-duplicates of evaluation pages | not adopted |
| MobileNetV4-Conv-M (timm) as the own classifier | twice the size; 67 flips against 35 of v4 in 9891 cases; its validation loss rose from the tenth epoch on | rejected |
| TOO_FEW_LINES pages report the classifier's angle instead of the regressor's | the gate changes only 6 of 900 cases (regressor flips 5 to 0, confidence and review identical); the dev dump has 59 flips with the regressor's angle against 51; SmartDoc cropped flips 25 to 14 (§15) | **adopted** (v4.3.1) |

## 11.2 Fine tilt

| idea | result | decision |
|---|---|---|
| ±45° wrap in the line-angle estimator (circular mean of 4θ) | pass-1 errors > 5° 18 to 7; ≤ 1° 93.0 to 94.0 % (§8) | **adopted** |
| weight Hough lines by length | ≤ 1° fell to 66-89 % on photo cells: long desk and page edges dominate (§8) | rejected |
| the usual order: quadrant first, then the `deskew` package within ±15° (instead of tilt first, then quadrant) | same pages, tilts up to 15°: 14.6 % wrong quadrants with a light classifier and 0.4 % with our own, against 0.0 %; any angle: 41.8 and 22.5 against 0.0 %, because the classifiers then see crooked pages; 200 cut-out camera frames: within 1° 40-43 against 69.5 %, about four times the time of a whole docangle call (`reports/coarse_first_2026_12.txt`) | rejected |
| global projection-profile estimator as arbiter or as pass 2 | worse than Hough (54 against 7 errors > 5°; 29 against 21) (§7, §8) | rejected |
| Hough pass 2 plus projection polish | ≤ 0.5° better on scans, ≤ 1° worse on photos, +10 ms | rejected |
| **Fourier radial projection replaces both Hough passes** | ≤ 1° 90.2 to 93.8 %, errors > 5° 95 to 51 in 2800 paired cases, 7-8 ms faster; DISE-2021 ≤ 1° 89.3 to 94.3 % (§10) | **adopted** (v4.2.0) |
| Hough-versus-Fourier disagreement as a confidence alarm | fired 6 times in 1260 cases, 5 on correct pages | removed after v4.5 |
| 800 px instead of 1000 px working canvas | −6 ms, only 44.6 % of angles within 0.05° of the baseline | rejected by the accuracy guard (§8) |
| Hough pass 1 in strips | a small saving (not stored) but the line set changes; Hough estimator only | removed after v4.5 |
| speculative pass 2 (Hough while the classifiers run) | −7 ms, flips 39 against 39 | adopted for v4.1; made obsolete by the Fourier tilt |

## 11.3 Confidence and review

| idea | result | decision |
|---|---|---|
| the original confidence `0.55·posterior + 0.45·min(1, lines/80)` | structurally unable to review a page with 80 or more lines; never calibrated (§11) | replaced |
| learned review score (logistic regression, nine features) | accepted flips 13 to 3-5 at the old review rate (`reports/calibrate_e2.txt`); not compared with the new rule at an equal review rate, and the parameter-free rule needs no fitting | not adopted |
| **posterior of the chosen quadrant minus 0.30 if the regressor acted; review below 0.90** | external pools: review 9.7 % to 3.8 %, accepted flips 10 to 6; primary pools: small, unproven gain (§11) | **adopted** (v4.3.0) |
| **review below 0.95 instead of 0.90** (with the classifier v5) | main benchmark: accepted flips 2 instead of 6, review 0.67 instead of 0.43 %; 4500 other cases 4 instead of 5, 1.38 instead of 1.02 % | **adopted** |
| line count as a review signal | no signal for fine-angle errors in any line-count bucket | dropped (`TOO_FEW_LINES` stays as a separate gate) |
| let an OCR engine settle the flagged pages: read each in all four quadrants, or only in docangle's answer and its half turn, and trust the best reading (Tesseract 5.5.3, PaddleOCR mobile and medium; `bench/ocr_judge_eval.py`) | 143 flagged pages of the main benchmark's cases (7 pools, uniform angles), docangle wrong on 58 of them (40.6 %): 39 by a half turn, 19 by a quarter turn. The best of four readings by number of confident words is right on 37-45 % (Tesseract) and 40-46 % (PaddleOCR) of them, against 59.4 % for docangle itself; by mean confidence PaddleOCR is right on 69-73 %, but on only 67-72 % of the 89 unflagged control pages, on which docangle is right every time, so no reading can replace docangle's answer. Settling a page only when its best reading has at least 1.5 times the confident words of the next: Tesseract settles 47-55 of the 143 with 0-3 wrong, PaddleOCR mobile reading two quadrants settles 125 with 14 wrong, medium 61 with 7. On the correctly turned page Tesseract finds no confident word in 55-63 % of the flagged pages, PaddleOCR in 2-4 %: the unsettled pages are mostly beyond Tesseract, not unreadable. Engine, rule and quadrant count were compared on these same pages and not confirmed on new cases; English OCR model only (`reports/ocr_judge/analysis.txt`) | not adopted: at best 51 of 6300 cases leave the review queue (0 wrong), and it needs an OCR engine, which the pipeline does not otherwise depend on |

**What the flagged pages have in common** (3600 cases of the four pools that have flags, 141 flagged; `reports/flag_pattern_v4_4.txt`, `bench/flag_pattern.py`). Share flagged by pool and level (scan, photo_easy, photo_hard): CORD receipts 6.7, 5.3, 10.7 %; DocLayNet 1.3, 4.7, 5.3 %; invoices 1.3, 2.7, 4.0 %; rvl_heldout 1.3, 2.0, 1.7 %. The first reason of the flagged pages: plain low confidence 69, `REGRESSOR_OVERRIDE` 47, `TOO_FEW_LINES` 15, `LOW_LCNET_SCORE` 10; the median number of text lines is 57 against 152 on the pages that are not flagged. Inside a pool the flagged pages are the less sharp ones (AUROC of the sharpness of the source page 0.21 to 0.37 in three of four pools; 0.5 would be no difference) and the ones with fewer text lines (0.17 to 0.39 in the same three); a fine tilt of 30° or more from the quarter turns, near the 45° ambiguity, flags 5.4 % against 3.2 %; the quadrant of the page (upright 4.5 %, upside down 3.5 %, quarter turn 3.9 %) and the size of the source page make no consistent difference. So the flag is mostly about pages whose letters the two classifiers cannot judge (receipts, low detail, hard photographs), not about missing text. Sharpness here is the variance of the Laplacian, which also falls when a page has less fine text, so blur and sparse text are not separated; the degradations are simulated.

## 11.4 Optional features

| idea | result | decision |
|---|---|---|
| multi-page consensus | flips 6 to 2, accepted flips 3 to 0, reviews 23 to 6 when pages share an orientation; an odd page in ten is always reviewed (§13) | opt-in |
| document finder for photos with much background | SmartDoc whole frames ≤ 1° 42.9 to 73.1 %, flips 6.4 to 3.9 % (926 frames, every 25th; chapter 5 uses every 50th, 420 frames: 46.4 to 75.5 %, 7.6 to 3.3 %), but a few angles of normal pages move (§22) | opt-in in v4.4, see the next row |
| **document finder on by default**, and a sure answer on the whole image beats an unsure one on the cut-out part | the finder alone raised the flips of the 6300 benchmark cases from 64 to 70; with the fallback 62, accepted flips 6 to 4, accepted errors of 5-45° 6 to 3, 59 angles better and 6 worse. 420 SmartDoc frames: flips 25 to 14, review 20.5 to 10.2 %, ≤ 1° 46.2 to 74.5 %, accepted errors of 5-45° 26 to 10 | **adopted** |
| judge the finder's region by its contrast to the background | the distributions of right and wrong regions overlap | rejected |
| faster profiles (fewer views) | one own view instead of two: −12 % time, +31 % throughput, non-inferior on the dev dump; profiles that also drop PP-LCNet views (−17 to −20 % time, +49 to +63 % throughput) are riskier, and removing PP-LCNet costs +7 accepted flips [+1, +15]; all unproven on real photos (§15, chapter 8.5) | opt-in |
| GPU for the three ONNX models | identical results, 2× faster, half the CPU (§19, v4.4); about a third less of both with 5.0 (chapter 8.4) | opt-in (`ort_provider="cuda"`) |
| PDF JPEG fast path | 6.9 s to 2.7 s for a synthetic 100-page JPEG-scan PDF; angles within 0.05° on 98 % | opt-in (`pdf_fast_path`) |

## 11.5 Robustness, speed and output quality

| change | evidence | decision |
|---|---|---|
| lock around every PDFium call | threaded batches crashed or returned unreadable pages (90 of 300 renders failed without it) (§16) | **fixed** (v4.3.1) |
| lean batch settings (ONNX threads do not spin, OpenCV on one thread) | identical results on 96 pages, 30-35 % less CPU (§18) | adopted in the CLI for batches |
| classifier pre-processing: resize once, rotate the small image, table-lookup normalisation | 700 cases: angles 100 % identical, confidence within 0.002, 40.2 to 37.7 ms (§4.4) | **adopted** |
| the line search for `TOO_FEW_LINES` stops when the sixth of the page with most edges has 8 segments, else it searches the whole page | 7226 images (the main benchmark and 926 camera frames) and 356 of pages without text: the gate changed on 2 of 8878 canvases, both text pages that the old search had missed, and both answers stay right; a JPEG page takes 18.2 instead of 33.2 ms (1 MP) and 27.3 instead of 42.5 ms (A4 at 300 dpi) (`reports/line_gate_2026_12.txt`) | **adopted** |
| decode large JPEGs at reduced scale | −10 ms, accuracy equal within noise (§8) | adopted |
| straightened image: lossless quarter turns, no resampling for tilts < 0.1°, bicubic otherwise | sharpness kept 53 % to 73-77 % per pass; no OCR effect (PaddleOCR 99.1 against 99.1, Tesseract 97.2 against 97.0) (§20) | **adopted** as data hygiene (v4.3.2) |
| load pip-installed CUDA libraries without `LD_LIBRARY_PATH`; refuse to run silently on the CPU | ONNX Runtime used to fall back silently (§21) | **fixed** (v4.3.3) |
| crop the white border added by straightening before the OCR | 45° pages double in area, OCR time follows (r = 0.92), a 6 GB GPU ran out of memory once (§21) | adopted in the OCR tool |
| static int8 quantisation of both classifiers (QDQ, per-channel weights, percentile calibration on 420 and 840 tensors taken from the real pipeline; `bench/quantize_models.py`) | files 16.8 to 4.7 MB and 6.8 to 1.9 MB, but the class changed for 9.5 % (own classifier) and 18.7 % (PP-LCNet) of fresh views, and on this CPU (AVX2, no int8 dot-product instructions) int8 was slower: 7.1 to 8.0 ms and 4.2 to 19.1 ms per call (`reports/int8_quantization.txt`, re-measured on mains power). Accuracy guard on 400 cases: flips 4 to 11, ≤ 1° 98.2 to 96.5 %, only 98.0 % of angles within 0.05° (99 % required), worse by more than 0.25° in 7 cases and better in none, 29.7 to 40.3 ms (`reports/guard_int8.txt`) | rejected (this setting on this CPU; other settings and int8 hardware not tried) |

## 11.6 Other open-source tools

DocOrient, PP-DocLayoutV3 as a voter, docTR, the EfficientNetV2 model, Tesseract OSD and the textbook `minAreaRect` deskew were each measured; none was adopted. The controlled comparison is [chapter 5](05-comparison.md). Newer models measured in December 2026, alone and as an extra voter on the unclear pages (`reports/voters_2026_12.txt`): tinylens small, folio-orient, ocr-runner, occular-deskew and maxwoe. None is better than docangle on any set (best: occular-deskew, 6.7 % wrong against 0.5 % on simulated pages and 11.3 against 3.5 % on camera frames, 476 against 24 ms, and no licence stated). As a voter only tinylens helps on camera frames (33 to 18 wrong of 926 on top of the closer look), for another model and about 84 ms on the unclear pages: not adopted. The survey of estimators and reliability tricks that preceded the experiments is [`reports/METHOD_RESEARCH.md`](../reports/METHOD_RESEARCH.md).

## 11.7 Ideas not tried

| idea | why not yet |
|---|---|
| ascender/descender and mark-above/below cues as a veto to review | a survey measurement (not reproduced here) caught 9 of 18 upside-down flips on DISE-2021 at a cost of 3.6 % extra review; it needs a half-scale crop and was judged second to getting real data first |
| native-resolution glyph voter, attention-based pooling | highest ceiling, most work; the simpler closer look at four parts of the page is in use (11.1) |
| hard-case training data (binarised, dithered, typewriter scans, covers) | depends on whether the target documents contain such pages |
| a Tesseract engine run in parallel processes in the OCR tool | not needed for correctness |
| calibration of the confidence against fine-angle uncertainty | no data with real fine-angle ground truth |

## 11.8 Audit trail

The first step of the project was an audit of the predecessor (20 findings, F-01 to F-20: among them an OpenCV 5 crash, 180° flips under-reported, a silent missing model, an unvalidated confidence, training data of unknown certification, irreproducible models and test data, circular evaluation); each was either fixed in `docangle` or recorded as a known limit in [chapter 10](10-limitations.md). Behaviour-preserving clean-ups proposed by the redundancy analysis but not done (each would need an equivalence proof): split `analyze()` into a Fourier and a Hough path, one image loader instead of three, (the error instead of a silent `orient_cls_v1` fallback was done: a missing own classifier raises `ModelNotFoundError`).
