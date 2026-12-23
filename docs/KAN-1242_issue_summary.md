# KAN-1242 — Jira details and the exact issue we're facing

## Jira ticket

- **Ticket:** KAN-1242 — motorcycle helmet detector (crop-and-classify) for the TAG ID
  surveillance system.
- **Owner (Process 1, training rounds):** Thanawan
- **Reviewer (Process 2, leakage audit / dHash-chaining sign-off):** Arsalan
- **Dataset source/licence confirmation (Process 3):** Thanawan
- **Final sign-off (Process 4):** Dr. Cherry — held until Process 2 is posted
- **Architecture:** crop-and-classify — a vehicle detector proposes a box, the box is
  cropped (20% padding) and resized to 160x160, a binary classifier (helmet /
  no_helmet) runs on the crop.

### Level 1 acceptance bar (quoted from the ticket decision)

> The Level 1 bar is recall of at least 70% and false alarms of at most 5%.

Measured on two splits:
- **test** — held-out clips from the same camera locations used in training.
- **OOD ("unseen locations")** — clips from camera locations never seen in training,
  the harder generalization check.

### The decision that opened this round of work

> Level 1 is not fully met. Crop-and-classify round 4 reaches recall 75.0% at 5.3%
> false alarms on the test split, and 72.2% at 5.9% on unseen locations... Recall
> passes, and false alarms are 0.3 and 0.9 points over. The head detector alone
> stays at 38.2% recall. Step 5, the ERA integration, stays closed. The report says
> the boxes in this test are the ground-truth boxes, not a vehicle detector's, and
> there is no elevated-view test yet.

Two problems were flagged with round 4's "pass" numbers:
1. **False alarms were over the 5% cap** on both splits (small misses: +0.3 and +0.9
   points).
2. **The boxes used in that test were ground-truth boxes**, not boxes from a real
   vehicle detector — so the result does not reflect how the system will actually
   run in production (a real detector's boxes are looser/less accurate than
   hand-labelled ground truth).

**Process 1 instruction:** run the next round with a stricter false-alarm cap, then
swap in a real vehicle detector, then test the elevated-view case. Post recall and
false alarms on both splits again.

## The exact issue we are facing

**Once the ground-truth boxes are replaced with boxes from a real vehicle detector
(the condition that will actually exist in production), recall collapses and false
alarms spike — by a lot, not a little.**

| Condition | Test recall / FPR | OOD recall / FPR |
|---|---|---|
| Round 4 — ground-truth boxes (the original, too-easy test) | 75.0% / 5.3% | 72.2% / 5.9% |
| Rounds 5-10 — real detector boxes, **zero-shot** (generic COCO "motorbike" class) | best found: 48.9% / 4.5% | best found: 30.9% / 5.9% |
| **Round 12 — real detector boxes, detector fine-tuned on this domain's own data (current best)** | **72.2% / 5.3%** | **71.6% / 6.1%** |

So the issue, precisely:
- A zero-shot (off-the-shelf, never trained on this camera domain) vehicle detector
  produces boxes too imprecise for the 160x160 crop-and-classify design to work —
  recall roughly halves and false alarms roughly triple-to-quadruple versus the
  ground-truth-box numbers that were originally (incorrectly) reported as close to
  passing. No combination of more/better training data, threshold tuning, or
  box-jitter augmentation closed this gap on its own (best found: 48.9% test / 30.9%
  OOD recall — a 23-41 point shortfall versus the 70% bar).
- **Fine-tuning the same detector architecture on this domain's own vehicle box
  annotations** (data that already existed, just never used to train the detector
  itself) closed almost the entire gap: round 12 reaches 72.2% / 5.3% (test) and
  71.6% / 6.1% (OOD) — recall clears the 70% bar on **both** splits for the first
  time under real, production-like conditions.
- **This is still not a clean Level 1 pass**: false alarms are marginally over the
  5% cap on both splits (+0.3 points test, +1.1 points OOD) — the same small size of
  miss round 4 had, now reproduced honestly against a real detector instead of
  ground-truth boxes.
- A follow-up attempt to fine-tune the detector on the *full* training set (10,790
  images instead of round 12's 2,000) did not help — it made per-object detection
  recall worse (coverage against ground truth dropped from ~80% to ~28-58%
  depending on score threshold), so that attempt was abandoned and round 12 remains
  the reported result.

**Bottom line:** recall is solved under realistic conditions; the remaining blocker
for Level 1 sign-off is false-alarm rate, by a small, consistent margin on both
splits (same ~0.3-1.1 point miss as the original round 4 result).

## What is still open on the ticket

- **Process 2** (Arsalan): leakage audit pass/fail and the dHash-chaining exception
  view — not done by Thanawan/this work, tracked separately.
- **Process 4** (Dr. Cherry): sign-off on the dHash-chaining exceptions — blocked on
  Process 2.
- **Elevated-view test**: attempted once using an excluded "out of scope" source
  (Vietnam head-level annotations spatially matched to detected vehicles) — result
  was a severe failure (40.8%/27.9%), but that test's own ground truth was
  approximated rather than vehicle-level, so it should be re-run properly with a
  real elevated-view vehicle dataset before being treated as representative.

Full experimental history (rounds 1-15, all data/scripts/numbers) is in
[`KAN-1242_Report.md`](../KAN-1242_Report.md) / [`KAN-1242_Report.pdf`](../KAN-1242_Report.pdf).
