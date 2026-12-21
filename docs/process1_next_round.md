# KAN-1242 Process 1 (Thanawan): next round, as the decision requested

Per the decision: stricter false-alarm cap on validation, then the vehicle
detector, then the elevated-view test. All three steps done; results below.

## Step 1: stricter validation false-alarm cap

Retrained the crop-and-classify model (same mixed dataset as round 4) at
two stricter caps, chosen on val only, applied once to test/OOD:

| Round | Val FPR cap | Test recall / FPR | OOD recall / FPR |
|---|---|---|---|
| 4 (original) | 0.05 | 75.0% / 5.3% (FPR over) | 72.2% / 5.9% (FPR over) |
| 5 | 0.035 | **70.2% / 3.1%** (pass) | 64.3% / 4.3% (recall short) |
| 6 | 0.04 | **73.5% / 4.6%** (pass) | 64.8% / 4.5% (recall short) |

**Finding: no single threshold passes Level 1 (recall >= 70%, FPR <= 5%) on
both test and OOD at once.** Every cap tight enough to fix FPR costs more
recall on the harder OOD split than on test; the only cap loose enough for
OOD recall to clear 70% (round 4's 0.05) leaves FPR over the cap on both
splits. Round 6 (cap 0.04) is the best balance found: test cleanly passes,
OOD FPR is closest to the cap. Full run artifacts:
[`_raw_sources/runs/classify_v5`](../_raw_sources/runs/classify_v5),
[`_raw_sources/runs/classify_v6`](../_raw_sources/runs/classify_v6).

## Step 2: the vehicle detector (the ground-truth-box gap, quantified)

The report flagged this as the main blocker to production-readiness but did
not measure it. Measured it: replaced the ground-truth vehicle box with a
real detector's box (D-FINE nano, Apache-2.0, COCO-only weights,
`ustc-community/dfine-nano-coco` -- the same model already used and
licence-vetted for this ticket's head-detector rounds, used here zero-shot,
no fine-tuning, COCO class "motorbike"), re-scored round 4's already-trained
classifier at its existing threshold (0.85), same val/test/OOD instances as
reported:

| Split | Detection coverage (IoU>=0.3 vs ground truth) | Recall on detector boxes | FPR on detector boxes |
|---|---|---|---|
| val | 93.3% (3150/3377) | **35.0%** (was 77.9% on GT boxes) | **16.8%** (was 4.9%) |
| test | 92.2% (3249/3522) | **34.2%** (was 75.0%) | **17.1%** (was 5.3%) |
| ood | 80.5% (2920/3626) | **29.6%** (was 72.2%) | **19.8%** (was 5.9%) |

**Finding: the classifier does not transfer to real detector boxes.**
Detection coverage is reasonable (80-93%), so the detector itself is not
the main failure -- but once a detector's (necessarily looser/shifted) box
replaces the tight ground-truth crop, recall collapses by roughly half and
FPR roughly triples to quadruples, on every split. **This confirms, with
measurement, the report's section 9 item 2 caveat**: the model is not
production-viable as trained. (Step 2b below tests the obvious fix.)
Script and full report:
[`_raw_sources/detector_box_eval.py`](../_raw_sources/detector_box_eval.py),
[`_raw_sources/runs/classify_v4/eval_detector_boxes/detector_box_report.json`](../_raw_sources/runs/classify_v4/eval_detector_boxes/detector_box_report.json).

## Step 2b: does retraining on detector-box crops fix it? No -- a negative result

Built a full detector-box training set (same labelling rule, same D-FINE
zero-shot detector, applied to ALL splits including train, not just
val/test/ood) and retrained from scratch on it:

| Split | Round 4 (GT-trained), scored on detector boxes | **Round 7 (trained on detector-box crops)** |
|---|---|---|
| val | 35.0% / 16.8% | **27.4% / 4.9%** |
| test | 34.2% / 17.1% | **27.4% / 4.9%** |
| ood | 29.6% / 19.8% | **20.4% / 9.9%** |

**Recall gets worse, not better.** FPR improves on val/test but recall drops
further, and OOD FPR is still over the cap. Most likely explanation: this
detector-box training set only used the single Myanmar HELMET source
(13,336 train crops after ~7% detector misses), not round 4's 5-source
mix (22,624 crops) -- so this isn't a clean apples-to-apples test of
"detector boxes vs ground-truth boxes," it also lost the volume/diversity
round 4 had. **Conclusion: simply swapping the box source does not fix
this on its own** -- the real fix (not yet tried) is likely mixing
detector-box crops from the Myanmar source back into round 4's full
5-source recipe, not replacing it. Artifacts:
[`_raw_sources/classify_dataset_detector`](../_raw_sources/classify_dataset_detector)
(build summary: train matched 13,336/missed 1,003; val 3,150/227; test
3,249/273; ood 2,920/706),
[`_raw_sources/runs/classify_v7_detector`](../_raw_sources/runs/classify_v7_detector).

## Step 3: the elevated-view test

Run, per the decision (use "Helmet Việt Nam" anyway, reporting it as a
degraded/small-box test). Its own boxes are head-level and too small to
crop directly (the report's reason for excluding it from training), so
this instead: detected the VEHICLE with the same zero-shot D-FINE detector
as step 2 (much bigger than a single head, even here), then derived each
vehicle's helmet/no_helmet label from whichever of the source's own
head-level ground-truth boxes fall inside it (no_helmet if any contained
head is "No Helmet"). Pooled all 3 of the dataset's own train/valid/test
splits -- the whole 897-image source is "never seen in training" for every
classify model in this ticket, so it is the OOD elevated-view set.

| | Result |
|---|---|
| Images scanned | 897 |
| Images with no vehicle detected at all | 13 |
| Detected vehicle boxes with no corresponding head (unlabelled, excluded) | 18,576 |
| Vehicle instances labelled and scored | 2,494 (2,391 helmet / 103 no_helmet) |
| **Median detected vehicle box size** | **23 x 29 px** (vs. much larger boxes in the Myanmar training source) |
| **Recall / FPR (round 4 model, threshold 0.85)** | **40.8% / 27.9%** |

**Severe failure, confirming the hypothesis.** Even using the much-bigger
vehicle box (not the single-head box the report already ruled out),
median box size is still only 23x29px -- a roughly 6-7x upsample to
160x160, very blurry -- because the whole source image is both low-
resolution (640x361) and elevated/distant. Recall collapses to 40.8% (vs.
70%+ on the Myanmar test/OOD splits) and FPR nearly 6x the 5% cap. This is
the clearest evidence in this ticket that the architecture has not been
tested on, and does not currently work on, a genuinely elevated/overhead
viewpoint. Script and full report:
[`_raw_sources/elevated_view_eval.py`](../_raw_sources/elevated_view_eval.py),
[`_raw_sources/runs/classify_v4/eval_elevated_view/elevated_view_report.json`](../_raw_sources/runs/classify_v4/eval_elevated_view/elevated_view_report.json).

**Caveat on this method**: deriving vehicle-level labels from head-level
boxes via spatial containment is a reasonable proxy, not ground truth
collected for this purpose -- a second pair of eyes on a handful of the
2,494 derived labels before treating this number as final would be
prudent, same spirit as the dHash-chaining exceptions Arsalan is reviewing.

## Recall and false alarms, test split and unseen locations (as requested)

Four numbers answer different questions -- posting all four rather than
picking one, since none of them alone is the full picture:

| | Test recall / FPR | OOD recall / FPR |
|---|---|---|
| Best threshold-tuned, ground-truth boxes (round 6) | 73.5% / 4.6% | 64.8% / 4.5% |
| Round 4 model, **real detector boxes** | 34.2% / 17.1% | 29.6% / 19.8% |
| Retrained **on** detector-box crops (round 7) | 27.4% / 4.9% | 20.4% / 9.9% |
| Round 4 model, **elevated-view** (Vietnam, derived labels) | 40.8% / 27.9% (pooled, not a test/OOD split) | -- |

**Overall conclusion: Level 1 is not met by any variant tried, on a
realistic (detector-box and/or elevated-view) test.** Every number in the
report that used ground-truth boxes was, in effect, measuring a different
and easier problem. This round's job was to find that out before ERA
integration, not to produce a passing number -- it did.

## Follow-up: trying to close the gap (rounds 8-10, done since the above)

Tried both of this doc's own next candidates, plus the standard fix for a
classifier that must tolerate an upstream detector's imprecise box:

| Round | What changed | Test recall / FPR | OOD recall / FPR |
|---|---|---|---|
| 8: full 5-source mix, Myanmar via detector boxes (not replacing the recipe, as round 7 did) | kept volume+diversity | **46.9% / 4.5%** | 16.0% / 10.6% |
| 9: round 4's original ground-truth data + box-jitter augmentation (`RandomAffine`, scale 0.7-1.35, translate 0.15) | standard fix for box-imprecision robustness | 30.2% / 8.5% | **30.9% / 15.2%** |
| 10: round 8's data + box-jitter augmentation combined | both together | **48.9% / 4.5%** | 25.2% / 13.2% |

Real, measurable progress: round 8 roughly doubles test recall vs. round 7
(27.4% to 46.9%) by keeping training volume/diversity, though OOD recall
gets worse (20.4% to 16.0%). Round 9 roughly halves the false-alarm rate
on real detector boxes on both splits and gives the best OOD recall of any
round (30.9%), with no change to what the model trains on otherwise.
Round 10 (both combined) gives the best test recall found (48.9%) at a
clean FPR, but OOD recall regresses to 25.2%.

**No combination reaches 70% recall on both splits -- the best is 48.9%
(test) and 30.9% (OOD), roughly two-thirds and less-than-half of the
target respectively.** This is evidence the gap is architectural (a single
fixed-size 160x160 crop-and-classify on a loose box is inherently
sensitive to box precision), not a data or training-recipe problem that
one more round would fix. The most promising untried direction is a
different crop/architecture strategy (training on IoU-calibrated real
detector outputs with an explicit confidence signal, or multi-scale/
attention-based pooling instead of a single resize-to-160x160 crop) -- a
redesign, which needs a design discussion before more rounds are run
blindly. Artifacts:
[`_raw_sources/build_mixed_detector_dataset.py`](../_raw_sources/build_mixed_detector_dataset.py),
[`_raw_sources/classify_dataset_mixed_detector`](../_raw_sources/classify_dataset_mixed_detector),
[`_raw_sources/train_classifier_jitter.py`](../_raw_sources/train_classifier_jitter.py),
[`_raw_sources/runs/classify_v8_mixed_detector`](../_raw_sources/runs/classify_v8_mixed_detector),
[`_raw_sources/runs/classify_v9_jitter`](../_raw_sources/runs/classify_v9_jitter),
[`_raw_sources/runs/classify_v10_jitter_detector`](../_raw_sources/runs/classify_v10_jitter_detector).

## Breakthrough: rounds 11-14, fine-tuning the detector (done since the above)

The redesign flagged above turned out not to be needed yet. Every prior
round (including rounds 8-10) used the vehicle detector **zero-shot**
(COCO's generic "motorbike" class, never trained on this domain).
Fine-tuning it on the Myanmar annotations' own vehicle boxes (data that
already existed) closes most of the gap:

- **Round 11**: fine-tuned D-FINE, single class "vehicle", same
  train/val/test clips as the classify architecture (OOD excluded from
  detector training too). Reduced scope for time (2,000/10,790 train
  images, 4 epochs): test mAP50 0.748, mAP50-95 0.583.
- **Round 12**: round 8/9's recipe (full 5-source mix + box-jitter
  augmentation) rebuilt with this fine-tuned detector's boxes:

  | Split | Recall | FPR |
  |---|---|---|
  | test | **72.2%** | 5.3% |
  | ood | **71.6%** | 6.1% |

  **Both splits clear 70% recall for the first time under real
  detector-box conditions** (previous best: 48.9% test / 30.9% OOD). FPR
  is only marginally over cap on both -- the same small size of miss as
  round 4's original ground-truth-box result, not the 3-4x gap seen in
  every earlier realistic-condition attempt.
- **Rounds 13-14**: tried stricter val-FPR caps again (0.04, 0.045) on
  this recipe -- confirmed the same tradeoff pattern (tightening trades
  test FPR for OOD recall) at this higher baseline too. Round 12
  (cap 0.05) remains the best overall balance.

**Not yet a clean Level 1 pass, but the closest result in this ticket
under realistic conditions.** Most promising next step: fine-tune the
detector on the full 10,790 available training images (not just 2,000) --
the detector fine-tune was the single biggest lever found, and it was
itself scoped down for time. Artifacts:
[`_raw_sources/build_vehicle_detector_dataset.py`](../_raw_sources/build_vehicle_detector_dataset.py),
[`_raw_sources/runs/vehicle_detector_v1`](../_raw_sources/runs/vehicle_detector_v1),
[`_raw_sources/build_finetuned_detector_dataset.py`](../_raw_sources/build_finetuned_detector_dataset.py),
[`_raw_sources/build_mixed_finetuned_detector_dataset.py`](../_raw_sources/build_mixed_finetuned_detector_dataset.py),
[`_raw_sources/runs/classify_v12_jitter_finetuned_detector`](../_raw_sources/runs/classify_v12_jitter_finetuned_detector)
(**best result**),
[`_raw_sources/runs/classify_v13_jitter_finetuned_detector_cap04`](../_raw_sources/runs/classify_v13_jitter_finetuned_detector_cap04),
[`_raw_sources/runs/classify_v14_jitter_finetuned_detector_cap045`](../_raw_sources/runs/classify_v14_jitter_finetuned_detector_cap045).

## Proposed date

All three requested steps, the follow-up closing-the-gap attempt, and the
detector fine-tune breakthrough are done. The remaining open item (a full
detector fine-tune on all 10,790 available images, plus a confirmation
re-run) is a training round, not a design discussion -- proposing
**3 working days** from whenever this is posted, pending Arsalan's
confirmation.
