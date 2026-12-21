# KAN-1242 — Helmet Detector: Results Report

## 🚀 Headline finding: mixing datasets pushes recall past Level 1's 70% bar for the first time

Round 4 mixed the HELMET/Myanmar vehicle-level crops (round 3) with head-level crops from the 4 original per-head detection sources (CCTV, CVEnvision, Helmet4, Night2 — each respecting its own existing split so no new leakage). "Helmet Việt Nam" was checked and excluded: its boxes are ~7×7px median, too small to crop usefully. Training crops grew from 14,339 to 22,624:

| Metric | val | test (one-time exam) | **OOD (4 unseen locations)** |
|---|---|---|---|
| Recall (no_helmet) | 77.9% | **75.0%** | **72.2%** |
| FPR (false alarms on helmet-wearers) | 4.9% | 5.3% | 5.9% |
| Precision | 89.9% | 87.4% | 96.0% |

**Recall now clears the 70% Level 1 bar on both the official test split and the unseen-location OOD check — the first time any approach in this ticket has crossed that line for the alert class.** FPR is only marginally over the 5% cap (0.3–0.9 points, vs. multi-point misses in every prior round). A diagnostic threshold sweep (not used to replace the official result) shows a slightly stricter val-side cap would likely close this last gap — planned for the next round. Full details in [KAN-1242_Report.md §6d](/C:/Users/Apo/Desktop/KAN_work/kan1242/KAN-1242_Report.md).

---

## Prior finding: crop-and-classify (HELMET-only) already far closer to Level 1 than direct head detection

A newly downloaded public dataset (**HELMET**, Myanmar CCTV, CC BY 4.0, all 910 clips, all 7 zip parts) turned out to have **per-vehicle** boxes, not per-head boxes — labels like `DNoHelmetP1NoHelmetP2Helmet` encode every occupant's helmet status inside one vehicle-sized box. Instead of forcing this into the head-detection pipeline, this was used to prototype the alternative architecture discussed earlier: **detect the vehicle, then classify the crop** as "helmet" (everyone compliant) or "no_helmet" (at least one occupant isn't).

Built a classify dataset (24,864 crops) split by **camera location** — 8 locations for train/val/test, **4 entirely unseen locations held out as OOD**, mirroring the project's "hold out a whole source" rule. Trained a ResNet18 classifier (3 rounds; round 3 uses all 910 clips vs. 434 in rounds 1-2):

| Metric | val | test (one-time exam) | **OOD (4 unseen locations)** |
|---|---|---|---|
| Recall (no_helmet) | 71.2% | 66.6% | **68.7%** |
| FPR (false alarms on helmet-wearers) | 4.8% | 5.6% | 7.3% |
| Precision | 85.4% | 80.7% | 94.9% |

**Compare to the best head-detection OOD result (round 10): `head_no_helmet` OOD recall was 0.2%.** This prototype gets **68.7% recall on camera locations never seen in training** — roughly 340x better than head-detection, and was the closest any approach in this ticket had come to Level 1 before the mixed-data round above. Full details in [KAN-1242_Report.md §6d](/C:/Users/Apo/Desktop/KAN_work/kan1242/KAN-1242_Report.md).

---

## ⚠️ Prior headline finding: severe generalization gap in the direct head-detection approach (round 7, OOD test)

Every result below that comes from "the test split" only measures performance on images from the *same* sources/cameras as training. When the manual's required check was finally done — holding one whole public dataset (Helmet4) out entirely, never seen in training — **the model essentially failed to detect anything on it**:

| Metric | In-distribution test | **Out-of-distribution test (Helmet4, never seen)** |
|---|---|---|
| mAP50 | 36.7% | **1.4%** |
| `helmet` box recall | 28.2% | **0.1%** |
| `head_no_helmet` box recall | 12.3% | **0.3%** |
| `head_no_helmet` image-level recall | 26.6% | **8.0%** |
| FPR on normal images | 5.3% | 5.1% (stays similar) |

**This means none of the "recall" numbers below should be read as a real-world performance estimate on a new, unseen camera.** They measure how well the model learned the specific sources it was trained on, not general helmet detection. This is the single most important result from this whole ticket and should take priority over any further in-distribution tuning.

## ✅ Update (round 10): partial breakthrough — `helmet` generalizes once viewpoint matches, `head_no_helmet` still doesn't

Round 9 tried adding night-time data (wrong axis — didn't help). Round 10 added an elevated overhead-camera dataset (Vietnam traffic cam, genuinely different installation/country) to specifically match the OOD test's viewpoint:

| Metric | Round 7 (no viewpoint diversity) | Round 9 (night, wrong axis) | Round 10 (Vietnam overhead, right axis) |
|---|---|---|---|
| OOD mAP50 | 1.4% | 2.5% | **21.2%** |
| OOD `helmet` box recall | 0.1% | ~0% | **32.5%** |
| OOD `head_no_helmet` box recall | 0.3% | 0% | 0.2% |
| OOD image-level alert recall | 8.0% | 0.27% | 1.6% |

**This confirms the camera-angle/viewpoint hypothesis.** `helmet` detection generalized dramatically better once the model saw matching-viewpoint training data. But `head_no_helmet` (the actual alert class) barely moved — almost certainly because the new source had 3,487 `Helmet` boxes but only 205 `No Helmet` boxes, so there wasn't enough signal to teach that specific concept from the new angle. **Next step: find more elevated-viewpoint data specifically rich in no-helmet/violation examples, not just more helmet-positive volume.**

---

## Round 2 — best in-distribution result

**Model:** D-FINE nano, 120 cumulative epochs, original 3-source dataset (1,709 images)
**Split:** test (233 images, same sources as training)
**Threshold:** 0.2

| Class | Precision | Recall | F1 |
|---|---|---|---|
| `helmet` | 57.7% | 52.0% | 54.7% |
| `head_no_helmet` (alert class, box-level) | 37.0% | 10.8% | 16.7% |

| Image-level metric (`head_no_helmet` alert) | Value |
|---|---|
| Recall (% of real violations caught) | 38.2% |
| False-positive rate | 2.78% |
| Accuracy | 74.7% *(misleading — see note below)* |

### Acceptance criteria check (in-distribution only)

| Requirement | Target | Result | Status |
|---|---|---|---|
| `head_no_helmet` recall | ≥ 70% (Level 1) | 38.2% | ❌ Not met |
| False-positive rate | ≤ 5% (Level 1) | 2.78% | ✅ Met |
| `helmet` recall | ≥ 85% (Level 2, required round 1) | 52.0% | ❌ Not met |

**Level 1 not met even in-distribution** — and the round 7 OOD test shows the real-world gap is almost certainly far larger than this suggests.

---

## All rounds tried (10 total)

| Round | Setup | Key result | Outcome |
|---|---|---|---|
| 1 | 40 epochs, original dataset | `head_no_helmet` recall 30.3% | Baseline |
| **2** | **120 epochs (continued), original dataset** | **recall 38.2%, FPR 2.78%** | **Best in-distribution result** |
| 3 | 170 epochs (continued again), original dataset | recall 1.1% | Regressed — chained LR-schedule restarts |
| 4 | 60 epochs fresh, expanded dataset (+Helmet4, 3,717 imgs) | recall 18.9% | Underperformed — too few epochs for more data |
| 5 | 150 epochs fresh, expanded dataset | mAP50-95 0.227 (best ever), recall 3.9% | Threshold-sweep bug collapsed recall |
| 6 | 150 epochs fresh, expanded dataset, **threshold-sweep bug fixed** | recall 25.6%, FPR 5.0% | Fix confirmed working, still short of round 2 |
| 7 | 150 epochs fresh, **manual-compliant OOD methodology** (Helmet4 held out entirely) | **in-dist. recall 26.6%; OOD recall 8.0%** | **Revealed the generalization gap above** |
| 8 | 200 epochs fresh, same OOD-compliant dataset, different seed (777) | in-dist. recall 6.2%; **OOD recall 0.0%** | Worse than round 7 on every metric — confirms the gap is a data-diversity problem, not seed/training-luck variance |
| 9 | 150 epochs fresh, added genuine night-time data (Night 2) | in-dist. recall 9.1%; OOD recall 0.27% | Diversity added, but wrong axis — gap is likely viewpoint/angle, not lighting |
| 10 | 150 epochs fresh, added elevated overhead-camera data (Vietnam) | OOD `helmet` recall 0.1%→**32.5%**; OOD `head_no_helmet` recall still ~0% | **Confirms viewpoint hypothesis for `helmet`; `head_no_helmet` still data-starved for this viewpoint** |

Two real bugs were found and fixed along the way:
- **Dataset duplication** (CVEnvision and Vehicles-OpenImages both had hidden duplicate images straddling train/test) — fixed via deduplication.
- **Threshold-sweep granularity** in `era_ml/detector/evaluate.py` (only checked 0.1-step points, causing it to jump past a usable threshold) — fixed, widened to 0.025 steps.

**Round 8 take-away:** after 8 total rounds, more epochs and different random seeds consistently fail to close the generalization gap, including making it worse in this case (0% OOD recall — zero detections across 1,479 violation images). Further blind retraining on the same 4 sources is not recommended; the next productive step is sourcing genuinely diverse training data.

## Round 9: added genuine lighting diversity (night-time data) — did not close the gap

Searched for and found two candidates with different lighting conditions (all 4 prior sources were daytime-only): "Night 2" (CC BY 4.0, night-time, 6,360 images) and "Moto-LowLight-Testing" (CC BY 4.0, 12,789 images). **Important finding during integration: Moto-LowLight-Testing turned out to be the same camera/location as our original CCTV source** (same "A.L-6" watermark, same "THE HUNGRY FISH" signage, same day, just grayscale/reprocessed) — confirmed visually and via a 280-image cross-split dHash cluster. It was dropped entirely; it would have added duplicate-source contamination, not diversity.

Night 2 (genuinely distinct location/footage, deduplicated 6,360 → 1,019 unique images) was added to the train/val/test pool (not the OOD holdout). Retrained fresh, 150 epochs, then re-checked against the same held-out Helmet4 OOD set:

| Metric | Round 7 (3 sources) | Round 9 (+ Night 2) |
|---|---|---|
| In-distribution image-level recall | 26.6% | 9.1% |
| In-distribution FPR | 5.3% | 7.4% (now over the 5% limit) |
| OOD image-level recall (Helmet4) | 8.0% | 0.27% |
| OOD mAP50 | 1.4% | 2.5% |

**Adding night-time diversity did not close the gap, and in-distribution performance got worse too.** This points to a specific insight: the OOD gap is likely a **camera-angle/viewpoint** problem more than a lighting problem. The held-out Helmet4 set is elevated overhead highway-camera footage with small, distant subjects. None of our training sources — CCTV (different angle, narrow street), CVEnvision (curated close-up photos), or Night 2 (handheld night video) — share that elevated, distant viewpoint. Night-time diversity doesn't help if viewpoint/altitude is the actual missing dimension.

## Round 10: added elevated overhead-camera data — confirms the hypothesis, partially closes the gap

Searched specifically for elevated/overhead traffic-camera footage from a *different* installation than Helmet4 (to preserve the OOD holdout). Found **Helmet Việt Nam** (CC BY 4.0, 897 images, 7 distinct clips, no augmentation) — confirmed visually as a genuine Vietnamese overhead traffic-camera feed, verified zero dHash overlap with the held-out Helmet4 set. Retrained fresh, 150 epochs:

| Metric | Round 7 (no viewpoint diversity) | Round 9 (night, wrong axis) | Round 10 (Vietnam overhead, right axis) |
|---|---|---|---|
| OOD mAP50 | 1.4% | 2.5% | **21.2%** |
| OOD `helmet` box recall | 0.1% | ~0% | **32.5%** |
| OOD `head_no_helmet` box recall | 0.3% | 0% | 0.2% |
| OOD image-level alert recall | 8.0% | 0.27% | 1.6% |

**This confirms the viewpoint hypothesis — for `helmet`.** mAP and `helmet` recall both jumped dramatically once the model saw matching-viewpoint training data. `head_no_helmet` (the actual alert class) barely moved, most likely because the Vietnam source had 3,487 `Helmet` boxes but only 205 `No Helmet` boxes — plenty of signal for one class, almost none for the other. **The clearest next step: find more elevated-viewpoint data specifically rich in no-helmet/violation examples, not just more helmet-positive volume.**

---

## Note on accuracy

The 74.7% accuracy number (round 2, in-distribution) looks good but is misleading: clean/normal images (144) outnumber real violations (89) in the test set, so a model that never alerts at all would already score ~62% "accuracy" while catching zero violations. Recall and false-positive rate are the metrics that actually matter here.

---

## Bottom line

**Not fully ready for ERA integration, but the closest to Level 1 this ticket has gotten.** Direct head detection peaked at 9–38% in-distribution recall and near-zero OOD recall for `head_no_helmet` after 10 rounds. The crop-and-classify pivot, after mixing the HELMET/Myanmar data with the 4 original per-head datasets, gets **75.0% recall at 5.3% FPR on the official test split** and 72.2% recall at 5.9% FPR on 4 camera locations never seen in training — recall now clears the 70% bar, with FPR only marginally over the 5% cap. The clear next steps: one more round with a stricter val-side threshold margin to close the FPR gap, build a real upstream vehicle detector, and test against genuinely elevated-viewpoint footage (not yet covered by this dataset mix). Full methodology, dataset/licence details, and the audit history are in [KAN-1242_Report.md](/C:/Users/Apo/Desktop/KAN_work/kan1242/KAN-1242_Report.md).
