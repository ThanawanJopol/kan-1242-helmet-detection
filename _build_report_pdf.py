"""Builds KAN-1242_Report.pdf: the full markdown report, styled as a formatted
document, with charts generated from its own tables inserted at the relevant
sections. Uses matplotlib for charts and headless Edge (Chromium) to print
the styled HTML to PDF -- no extra system dependencies needed on Windows.
"""
import os
import re
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import markdown

BASE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(BASE, "_report_assets")
os.makedirs(ASSETS, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
})
COLOR_PASS = "#2e7d32"
COLOR_FAIL = "#c62828"
COLOR_NEUTRAL = "#1565c0"
COLOR_ACCENT = "#ef6c00"


def save(fig, name):
    path = os.path.join(ASSETS, name)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


# --- Chart 1: detector rounds 1-6, test-split headline metrics -------------
rounds = ["R1", "R2*", "R3", "R4", "R5", "R6"]
helmet_recall = [31.2, 52.0, 27.1, 7.2, 2.8, 44.8]
alert_recall = [30.3, 38.2, 1.1, 18.9, 4.3, 25.6]
fpr = [3.47, 2.78, 0.66, 4.09, 0.0, 5.0]

fig, ax = plt.subplots(figsize=(7.5, 4))
x = range(len(rounds))
w = 0.27
ax.bar([i - w for i in x], helmet_recall, width=w, label="helmet recall", color=COLOR_NEUTRAL)
ax.bar(x, alert_recall, width=w, label="head_no_helmet alert recall", color=COLOR_ACCENT)
ax.bar([i + w for i in x], fpr, width=w, label="FPR (normal images)", color=COLOR_FAIL)
ax.axhline(70, color="gray", linestyle="--", linewidth=1, label="Level 1 recall target (70%)")
ax.axhline(5, color="black", linestyle=":", linewidth=1, label="FPR cap (5%)")
ax.set_xticks(list(x)); ax.set_xticklabels(rounds)
ax.set_ylabel("%")
ax.set_title("Detector rounds 1-6: test-split results (*R2 = best)")
ax.legend(fontsize=7.5, loc="upper right")
fig.tight_layout()
chart1 = save(fig, "chart1_rounds_1_6.png")

# --- Chart 2: round 7 generalization gap, in-distribution vs OOD ----------
metrics = ["mAP50", "helmet\nbox recall", "head_no_helmet\nbox recall", "alert\nimage recall", "FPR"]
in_dist = [36.7, 28.2, 12.3, 26.6, 5.3]
ood = [1.4, 0.1, 0.3, 8.0, 5.1]
fig, ax = plt.subplots(figsize=(7.5, 4))
x = range(len(metrics))
w = 0.35
ax.bar([i - w / 2 for i in x], in_dist, width=w, label="In-distribution test", color=COLOR_NEUTRAL)
ax.bar([i + w / 2 for i in x], ood, width=w, label="OOD test (Helmet4, unseen)", color=COLOR_FAIL)
ax.set_xticks(list(x)); ax.set_xticklabels(metrics, fontsize=8)
ax.set_ylabel("%")
ax.set_title("Round 7: the generalization gap (same model, two test sets)")
ax.legend(fontsize=8)
fig.tight_layout()
chart2 = save(fig, "chart2_round7_gap.png")

# --- Chart 3: rounds 7/9/10 OOD progression (viewpoint-diversity hypothesis)
labels = ["R7\n(no viewpoint\ndiversity)", "R9\n(+ night,\nwrong axis)", "R10\n(+ Vietnam overhead,\nright axis)"]
ood_map50 = [1.4, 2.5, 21.2]
ood_helmet_recall = [0.1, 0.3, 32.5]
ood_alert_box_recall = [0.3, 0.0, 0.2]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
x = range(len(labels))
w = 0.26
ax.bar([i - w for i in x], ood_map50, width=w, label="OOD mAP50", color=COLOR_NEUTRAL)
ax.bar(x, ood_helmet_recall, width=w, label="OOD helmet box recall", color=COLOR_PASS)
ax.bar([i + w for i in x], ood_alert_box_recall, width=w, label="OOD head_no_helmet box recall", color=COLOR_FAIL)
ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("%")
ax.set_title("Rounds 7 -> 9 -> 10: testing the viewpoint-diversity hypothesis (OOD set)")
ax.legend(fontsize=8)
fig.tight_layout()
chart3 = save(fig, "chart3_viewpoint_hypothesis.png")

# --- Chart 4: crop-and-classify rounds 1-4 (val/test/OOD recall + FPR) -----
crounds = ["R1\n(3/7 parts)", "R2\n(heavy aug)", "R3\n(all 7 parts)", "R4\n(+ mixed sources)"]
val_recall = [67.5, 69.6, 71.2, 77.9]
test_recall = [67.0, 66.5, 66.6, 75.0]
ood_recall = [61.1, 64.1, 68.7, 72.2]
test_fpr = [5.8, 7.1, 5.6, 5.3]
ood_fpr = [6.9, 8.3, 7.3, 5.9]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4))
x = range(len(crounds))
ax1.plot(x, val_recall, marker="o", label="val recall", color=COLOR_NEUTRAL)
ax1.plot(x, test_recall, marker="o", label="test recall", color=COLOR_ACCENT)
ax1.plot(x, ood_recall, marker="o", label="OOD recall", color=COLOR_PASS)
ax1.axhline(70, color="gray", linestyle="--", linewidth=1, label="Level 1 target (70%)")
ax1.set_xticks(list(x)); ax1.set_xticklabels(crounds, fontsize=7.5)
ax1.set_ylabel("recall %"); ax1.set_title("Recall by split")
ax1.legend(fontsize=7)

ax2.plot(x, test_fpr, marker="o", label="test FPR", color=COLOR_ACCENT)
ax2.plot(x, ood_fpr, marker="o", label="OOD FPR", color=COLOR_PASS)
ax2.axhline(5, color="black", linestyle=":", linewidth=1, label="FPR cap (5%)")
ax2.set_xticks(list(x)); ax2.set_xticklabels(crounds, fontsize=7.5)
ax2.set_ylabel("FPR %"); ax2.set_title("False-positive rate by split")
ax2.legend(fontsize=7)
fig.suptitle("Crop-and-classify architecture: rounds 1-4", fontweight="bold")
fig.tight_layout()
chart4 = save(fig, "chart4_classify_rounds.png")

# --- Chart 5: best-of-each-architecture vs Level 1 acceptance bar ----------
fig, ax = plt.subplots(figsize=(7, 4))
cats = ["Detector R2\n(best, in-dist. only)", "Classify R4 test\n(one-time exam)", "Classify R4 OOD\n(unseen locations)"]
recalls = [38.2, 75.0, 72.2]
fprs = [2.78, 5.3, 5.9]
colors_recall = [COLOR_FAIL if r < 70 else COLOR_PASS for r in recalls]
colors_fpr = [COLOR_PASS if f <= 5 else COLOR_FAIL for f in fprs]
x = range(len(cats))
w = 0.35
bars1 = ax.bar([i - w / 2 for i in x], recalls, width=w, color=colors_recall, label="alert-class recall")
bars2 = ax.bar([i + w / 2 for i in x], fprs, width=w, color=colors_fpr, alpha=0.6, label="FPR")
ax.axhline(70, color="gray", linestyle="--", linewidth=1)
ax.axhline(5, color="black", linestyle=":", linewidth=1)
ax.set_xticks(list(x)); ax.set_xticklabels(cats, fontsize=8)
ax.set_ylabel("%")
ax.set_title("Best result per architecture vs. Level 1 acceptance bar")
ax.legend(fontsize=8)
for b, v in zip(bars1, recalls):
    ax.annotate(f"{v}%", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", fontsize=8)
for b, v in zip(bars2, fprs):
    ax.annotate(f"{v}%", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", fontsize=8)
fig.tight_layout()
chart5 = save(fig, "chart5_best_vs_target.png")

# --- Chart 6: section 6e step 1 - threshold-cap tradeoff (rounds 4/5/6) ----
caprounds = ["R4\ncap=0.05", "R5\ncap=0.035", "R6\ncap=0.04"]
cap_test_recall = [75.0, 70.2, 73.5]
cap_test_fpr = [5.3, 3.1, 4.6]
cap_ood_recall = [72.2, 64.3, 64.8]
cap_ood_fpr = [5.9, 4.3, 4.5]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
x = range(len(caprounds))
w = 0.35
ax1.bar([i - w / 2 for i in x], cap_test_recall, width=w, label="test recall", color=COLOR_NEUTRAL)
ax1.bar([i + w / 2 for i in x], cap_ood_recall, width=w, label="OOD recall", color=COLOR_ACCENT)
ax1.axhline(70, color="gray", linestyle="--", linewidth=1, label="Level 1 target (70%)")
ax1.set_xticks(list(x)); ax1.set_xticklabels(caprounds, fontsize=8)
ax1.set_ylabel("%"); ax1.set_title("Recall"); ax1.legend(fontsize=7)
ax2.bar([i - w / 2 for i in x], cap_test_fpr, width=w, label="test FPR", color=COLOR_NEUTRAL)
ax2.bar([i + w / 2 for i in x], cap_ood_fpr, width=w, label="OOD FPR", color=COLOR_ACCENT)
ax2.axhline(5, color="black", linestyle=":", linewidth=1, label="FPR cap (5%)")
ax2.set_xticks(list(x)); ax2.set_xticklabels(caprounds, fontsize=8)
ax2.set_ylabel("%"); ax2.set_title("FPR"); ax2.legend(fontsize=7)
fig.suptitle("Step 1: no single val-FPR cap passes Level 1 on both test and OOD", fontweight="bold", fontsize=11)
fig.tight_layout()
chart6 = save(fig, "chart6_threshold_cap_tradeoff.png")

# --- Chart 7: section 6e step 2 - GT boxes vs real detector boxes ----------
splits7 = ["val", "test", "ood"]
gt_recall = [77.9, 75.0, 72.2]
det_recall = [35.0, 34.2, 29.6]
gt_fpr = [4.9, 5.3, 5.9]
det_fpr = [16.8, 17.1, 19.8]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
x = range(len(splits7))
w = 0.35
ax1.bar([i - w / 2 for i in x], gt_recall, width=w, label="ground-truth boxes", color=COLOR_PASS)
ax1.bar([i + w / 2 for i in x], det_recall, width=w, label="real detector boxes", color=COLOR_FAIL)
ax1.axhline(70, color="gray", linestyle="--", linewidth=1)
ax1.set_xticks(list(x)); ax1.set_xticklabels(splits7)
ax1.set_ylabel("recall %"); ax1.set_title("Recall collapses"); ax1.legend(fontsize=7.5)
ax2.bar([i - w / 2 for i in x], gt_fpr, width=w, label="ground-truth boxes", color=COLOR_PASS)
ax2.bar([i + w / 2 for i in x], det_fpr, width=w, label="real detector boxes", color=COLOR_FAIL)
ax2.axhline(5, color="black", linestyle=":", linewidth=1)
ax2.set_xticks(list(x)); ax2.set_xticklabels(splits7)
ax2.set_ylabel("FPR %"); ax2.set_title("FPR triples-to-quadruples"); ax2.legend(fontsize=7.5)
fig.suptitle("Step 2: round 4 model scored on real detector boxes vs. ground truth", fontweight="bold", fontsize=11)
fig.tight_layout()
chart7 = save(fig, "chart7_detector_box_gap.png")

# --- Chart 8: section 6e step 2b - retrain on detector-box crops -----------
splits8 = ["val", "test", "ood"]
r4_on_det_recall = [35.0, 34.2, 29.6]
r7_recall = [27.4, 27.4, 20.4]
r4_on_det_fpr = [16.8, 17.1, 19.8]
r7_fpr = [4.9, 4.9, 9.9]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
x = range(len(splits8))
w = 0.35
ax1.bar([i - w / 2 for i in x], r4_on_det_recall, width=w, label="R4 (GT-trained)", color=COLOR_NEUTRAL)
ax1.bar([i + w / 2 for i in x], r7_recall, width=w, label="R7 (trained on detector boxes)", color=COLOR_ACCENT)
ax1.axhline(70, color="gray", linestyle="--", linewidth=1)
ax1.set_xticks(list(x)); ax1.set_xticklabels(splits8)
ax1.set_ylabel("recall %"); ax1.set_title("Recall: R7 is worse, not better"); ax1.legend(fontsize=7)
ax2.bar([i - w / 2 for i in x], r4_on_det_fpr, width=w, label="R4 (GT-trained)", color=COLOR_NEUTRAL)
ax2.bar([i + w / 2 for i in x], r7_fpr, width=w, label="R7 (trained on detector boxes)", color=COLOR_ACCENT)
ax2.axhline(5, color="black", linestyle=":", linewidth=1)
ax2.set_xticks(list(x)); ax2.set_xticklabels(splits8)
ax2.set_ylabel("FPR %"); ax2.set_title("FPR: improves on val/test, not OOD"); ax2.legend(fontsize=7)
fig.suptitle("Step 2b: retraining on detector-box crops does not fix the gap", fontweight="bold", fontsize=11)
fig.tight_layout()
chart8 = save(fig, "chart8_detector_retrain.png")

# --- Chart 9: section 6e step 3 - elevated-view test vs Level 1 ------------
fig, ax = plt.subplots(figsize=(6, 4))
cats9 = ["Round 4\n(Myanmar OOD)", "Round 4\n(elevated-view, Vietnam)"]
recalls9 = [72.2, 40.8]
fprs9 = [5.9, 27.9]
colors9r = [COLOR_PASS if r >= 70 else COLOR_FAIL for r in recalls9]
colors9f = [COLOR_PASS if f <= 5 else COLOR_FAIL for f in fprs9]
x = range(len(cats9))
w = 0.35
bars1 = ax.bar([i - w / 2 for i in x], recalls9, width=w, color=colors9r, label="recall")
bars2 = ax.bar([i + w / 2 for i in x], fprs9, width=w, color=colors9f, alpha=0.6, label="FPR")
ax.axhline(70, color="gray", linestyle="--", linewidth=1)
ax.axhline(5, color="black", linestyle=":", linewidth=1)
ax.set_xticks(list(x)); ax.set_xticklabels(cats9, fontsize=8.5)
ax.set_ylabel("%")
ax.set_title("Step 3: elevated-view (Vietnam) test fails severely")
ax.legend(fontsize=8)
for b, v in zip(bars1, recalls9):
    ax.annotate(f"{v}%", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", fontsize=8)
for b, v in zip(bars2, fprs9):
    ax.annotate(f"{v}%", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", fontsize=8)
fig.tight_layout()
chart9 = save(fig, "chart9_elevated_view.png")

# --- Chart 10: section 6f - rounds 8-10, closing-the-gap attempts ----------
r10labels = ["R4\n(GT, on det.\nboxes)", "R7\n(det.-box only,\nsingle source)",
             "R8\n(5-source +\ndet. boxes)", "R9\n(jitter aug,\nGT data)",
             "R10\n(jitter +\n5-source det.)"]
r10_test_recall = [34.2, 27.4, 46.9, 30.2, 48.9]
r10_ood_recall = [29.6, 20.4, 16.0, 30.9, 25.2]
r10_test_fpr = [17.1, 4.9, 4.5, 8.5, 4.5]
r10_ood_fpr = [19.8, 9.9, 10.6, 15.2, 13.2]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.3))
x = range(len(r10labels))
w = 0.35
ax1.bar([i - w / 2 for i in x], r10_test_recall, width=w, label="test recall", color=COLOR_NEUTRAL)
ax1.bar([i + w / 2 for i in x], r10_ood_recall, width=w, label="OOD recall", color=COLOR_ACCENT)
ax1.axhline(70, color="gray", linestyle="--", linewidth=1, label="Level 1 target (70%)")
ax1.set_xticks(list(x)); ax1.set_xticklabels(r10labels, fontsize=7)
ax1.set_ylabel("recall %"); ax1.set_title("Recall: progress, but none reaches 70%")
ax1.legend(fontsize=7)
ax2.bar([i - w / 2 for i in x], r10_test_fpr, width=w, label="test FPR", color=COLOR_NEUTRAL)
ax2.bar([i + w / 2 for i in x], r10_ood_fpr, width=w, label="OOD FPR", color=COLOR_ACCENT)
ax2.axhline(5, color="black", linestyle=":", linewidth=1, label="FPR cap (5%)")
ax2.set_xticks(list(x)); ax2.set_xticklabels(r10labels, fontsize=7)
ax2.set_ylabel("FPR %"); ax2.set_title("FPR: jitter augmentation helps most")
ax2.legend(fontsize=7)
fig.suptitle("Section 6f: closing-the-gap attempts, rounds 8-10", fontweight="bold", fontsize=11)
fig.tight_layout()
chart10 = save(fig, "chart10_closing_the_gap.png")

# --- Chart 11: section 6g - fine-tuned detector breakthrough ---------------
r11labels = ["R10\n(best, section 6f,\nzero-shot det.)", "R12\n(fine-tuned det.,\ncap=0.05)",
             "R14\n(fine-tuned det.,\ncap=0.045)", "R13\n(fine-tuned det.,\ncap=0.04)"]
r11_test_recall = [48.9, 72.2, 71.2, 67.7]
r11_ood_recall = [25.2, 71.6, 65.6, 67.1]
r11_test_fpr = [4.5, 5.3, 4.4, 4.0]
r11_ood_fpr = [13.2, 6.1, 6.9, 6.4]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.3))
x = range(len(r11labels))
w = 0.35
bars_t = ax1.bar([i - w / 2 for i in x], r11_test_recall, width=w, label="test recall", color=COLOR_NEUTRAL)
bars_o = ax1.bar([i + w / 2 for i in x], r11_ood_recall, width=w, label="OOD recall", color=COLOR_ACCENT)
ax1.axhline(70, color="gray", linestyle="--", linewidth=1, label="Level 1 target (70%)")
ax1.set_xticks(list(x)); ax1.set_xticklabels(r11labels, fontsize=7)
ax1.set_ylabel("recall %"); ax1.set_title("Recall: R12 clears 70% on both splits")
ax1.legend(fontsize=7)
for b, v in zip(bars_t, r11_test_recall):
    ax1.annotate(f"{v}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", fontsize=7)
for b, v in zip(bars_o, r11_ood_recall):
    ax1.annotate(f"{v}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", fontsize=7)
ax2.bar([i - w / 2 for i in x], r11_test_fpr, width=w, label="test FPR", color=COLOR_NEUTRAL)
ax2.bar([i + w / 2 for i in x], r11_ood_fpr, width=w, label="OOD FPR", color=COLOR_ACCENT)
ax2.axhline(5, color="black", linestyle=":", linewidth=1, label="FPR cap (5%)")
ax2.set_xticks(list(x)); ax2.set_xticklabels(r11labels, fontsize=7)
ax2.set_ylabel("FPR %"); ax2.set_title("FPR: R12 only marginally over cap")
ax2.legend(fontsize=7)
fig.suptitle("Section 6g: fine-tuning the detector closes most of the gap", fontweight="bold", fontsize=11)
fig.tight_layout()
chart11 = save(fig, "chart11_finetuned_detector_breakthrough.png")

# --- Chart 12: section 6h - seed stability + ensemble ----------------------
r12labels = ["R12\n(original)", "seed=7", "seed=99", "3-seed\nensemble"]
r12_test_recall = [72.2, 72.7, 71.5, 72.9]
r12_ood_recall = [71.6, 72.3, 69.5, 72.5]
r12_test_fpr = [5.3, 5.68, 4.98, 4.76]
r12_ood_fpr = [6.1, 8.95, 7.13, 7.13]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.3))
x = range(len(r12labels))
w = 0.35
bars_t = ax1.bar([i - w / 2 for i in x], r12_test_recall, width=w, label="test recall", color=COLOR_NEUTRAL)
bars_o = ax1.bar([i + w / 2 for i in x], r12_ood_recall, width=w, label="OOD recall", color=COLOR_ACCENT)
ax1.axhline(70, color="gray", linestyle="--", linewidth=1, label="Level 1 target (70%)")
ax1.set_xticks(list(x)); ax1.set_xticklabels(r12labels, fontsize=7)
ax1.set_ylabel("recall %"); ax1.set_title("Recall: stable across seeds and ensemble")
ax1.legend(fontsize=7)
for b, v in zip(bars_t, r12_test_recall):
    ax1.annotate(f"{v}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", fontsize=7)
for b, v in zip(bars_o, r12_ood_recall):
    ax1.annotate(f"{v}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", fontsize=7)
bars_tf = ax2.bar([i - w / 2 for i in x], r12_test_fpr, width=w, label="test FPR", color=COLOR_NEUTRAL)
bars_of = ax2.bar([i + w / 2 for i in x], r12_ood_fpr, width=w, label="OOD FPR", color=COLOR_ACCENT)
ax2.axhline(5, color="black", linestyle=":", linewidth=1, label="FPR cap (5%)")
ax2.set_xticks(list(x)); ax2.set_xticklabels(r12labels, fontsize=7)
ax2.set_ylabel("FPR %"); ax2.set_title("FPR: ensemble fixes test noise, not OOD's real gap")
ax2.legend(fontsize=7)
for b, v in zip(bars_tf, r12_test_fpr):
    ax2.annotate(f"{v}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", fontsize=7)
for b, v in zip(bars_of, r12_ood_fpr):
    ax2.annotate(f"{v}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", fontsize=7)
fig.suptitle("Section 6h: round 12 seed stability and 3-seed ensemble", fontweight="bold", fontsize=11)
fig.tight_layout()
chart12 = save(fig, "chart12_seed_stability_ensemble.png")

print("Charts written:", chart1, chart2, chart3, chart4, chart5, chart6, chart7, chart8, chart9, chart10, chart11, chart12, sep="\n  ")

# --- Build styled HTML from the markdown report -----------------------------
MD_PATH = os.path.join(BASE, "KAN-1242_Report.md")
with open(MD_PATH, encoding="utf-8") as f:
    md_text = f.read()

body_html = markdown.markdown(md_text, extensions=["tables", "fenced_code"])


def insert_after(html, marker_regex, img_rel_path, caption):
    """Inserts a figure block right after the first </table> or </p> following marker_regex."""
    m = re.search(marker_regex, html)
    if not m:
        return html, False
    tail_search_start = m.end()
    # find the end of the next table (or paragraph) after the heading, insert after it
    end_match = re.search(r"</table>|</p>", html[tail_search_start:])
    if not end_match:
        return html, False
    insert_at = tail_search_start + end_match.end()
    figure = (
        f'<div class="figure"><img src="{img_rel_path}" alt="{caption}">'
        f'<div class="caption">{caption}</div></div>'
    )
    return html[:insert_at] + figure + html[insert_at:], True


insertions = [
    (r"<h2>5\. Training rounds</h2>", "chart1_rounds_1_6.png",
     "Figure 1. Detector rounds 1-6, test-split headline metrics."),
    (r"holding out Helmet4", "chart2_round7_gap.png",
     "Figure 2. Round 7: the same model, in-distribution test vs. the held-out OOD set."),
    (r"Round 10: added elevated overhead-camera data", "chart3_viewpoint_hypothesis.png",
     "Figure 3. Rounds 7, 9 and 10: testing the viewpoint-diversity hypothesis on the OOD set."),
    (r"Architecture pivot: crop-and-classify", "chart4_classify_rounds.png",
     "Figure 4. Crop-and-classify rounds 1-4: recall and FPR by split."),
    (r"Step 1 . stricter validation false-alarm cap", "chart6_threshold_cap_tradeoff.png",
     "Figure 5. No single val-FPR cap passes Level 1 on both test and OOD at once."),
    (r"Step 2 . the vehicle detector", "chart7_detector_box_gap.png",
     "Figure 6. Round 4 scored on real detector boxes vs. ground truth: recall collapses, FPR multiplies."),
    (r"Step 2b . does retraining on detector-box crops fix it", "chart8_detector_retrain.png",
     "Figure 7. Retraining on detector-box crops (round 7) is worse than round 4 scored on detector boxes."),
    (r"Step 3 . the elevated-view test", "chart9_elevated_view.png",
     "Figure 8. The elevated-view (Vietnam) test fails severely against Level 1."),
    (r"Rounds 8-10: trying to close the gap", "chart10_closing_the_gap.png",
     "Figure 9. Rounds 8-10: real progress on recall and FPR, but none reaches Level 1."),
    (r"Rounds 11-14: fine-tuning the detector closes most of the gap", "chart11_finetuned_detector_breakthrough.png",
     "Figure 10. Round 12: both splits clear 70% recall for the first time under real detector-box conditions."),
    (r"Round 15 attempt .full-data detector fine-tune, abandoned. and the round-12 stability check", "chart12_seed_stability_ensemble.png",
     "Figure 11. Round 12 stability check: test's FPR miss is noise (ensembling fixes it); OOD's is not."),
]
for marker, img, caption in insertions:
    body_html, ok = insert_after(body_html, marker, img, caption)
    if not ok:
        print(f"WARNING: could not place chart for marker: {marker}", file=sys.stderr)

# Final summary chart goes right after section 6's acceptance table, near the top.
body_html, ok = insert_after(
    body_html, r"<h2>6\. Acceptance criteria comparison",
    "chart5_best_vs_target.png",
    "Figure 0. Best result per architecture tried, against the Level 1 acceptance bar.",
)
if not ok:
    print("WARNING: could not place summary chart", file=sys.stderr)

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>KAN-1242 Report</title>
<style>
  @page {{ size: A4; margin: 20mm 16mm; }}
  body {{ font-family: 'Segoe UI', Calibri, Arial, sans-serif; color: #1a1a1a; line-height: 1.5; font-size: 10.5pt; }}
  .cover {{ text-align: center; padding-top: 30%; page-break-after: always; }}
  .cover h1 {{ font-size: 26pt; color: #0d2f52; margin-bottom: 6px; }}
  .cover .subtitle {{ font-size: 13pt; color: #555; margin-bottom: 40px; }}
  .cover .meta {{ font-size: 10.5pt; color: #333; }}
  h1 {{ color: #0d2f52; border-bottom: 2px solid #0d2f52; padding-bottom: 4px; font-size: 17pt; margin-top: 28px; }}
  h2 {{ color: #0d2f52; border-bottom: 1px solid #b7c6d8; padding-bottom: 3px; font-size: 13.5pt; margin-top: 22px; page-break-after: avoid; }}
  h3 {{ color: #1565c0; font-size: 11.5pt; margin-top: 16px; page-break-after: avoid; }}
  p {{ margin: 6px 0; text-align: justify; }}
  strong {{ color: #0d2f52; }}
  table {{ border-collapse: collapse; width: 100%; margin: 10px 0 14px 0; font-size: 9pt; }}
  th, td {{ border: 1px solid #c7d2de; padding: 4px 7px; text-align: left; vertical-align: top; }}
  th {{ background: #eaf1fa; color: #0d2f52; }}
  tr:nth-child(even) td {{ background: #f7fafc; }}
  hr {{ border: none; border-top: 1px solid #d5dde5; margin: 18px 0; }}
  a {{ color: #1565c0; text-decoration: none; }}
  code {{ background: #eef2f6; padding: 1px 4px; border-radius: 3px; font-size: 9pt; }}
  .figure {{ text-align: center; margin: 14px 0; page-break-inside: avoid; }}
  .figure img {{ max-width: 92%; border: 1px solid #d5dde5; border-radius: 4px; }}
  .figure .caption {{ font-size: 8.5pt; color: #555; margin-top: 4px; font-style: italic; }}
  .badge-pass {{ color: #2e7d32; font-weight: bold; }}
  .badge-fail {{ color: #c62828; font-weight: bold; }}
</style>
</head>
<body>
<div class="cover">
  <h1>KAN-1242</h1>
  <div class="subtitle">Motorcycle Helmet Detector &mdash; Training &amp; Evaluation Report</div>
  <div class="meta">
    Reviewer: Arsalan &nbsp;|&nbsp; Sign-off: Dr. Cherry<br>
    Ten head-detection rounds + a crop-and-classify architecture pivot, mixed-dataset round 4<br>
    Generated as a formatted PDF from the source markdown report, with charts derived from its own tables.
  </div>
</div>
{body}
</body>
</html>
"""

html_out = HTML_TEMPLATE.format(body=body_html)
html_path = os.path.join(BASE, "_report_assets", "report.html")
with open(html_path, "w", encoding="utf-8") as f:
    f.write(html_out)
print("HTML written:", html_path)

# --- Render to PDF via headless Edge ---------------------------------------
pdf_path = os.path.join(BASE, "KAN-1242_Report.pdf")
edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
cmd = [
    edge, "--headless", "--disable-gpu", "--no-sandbox",
    f"--print-to-pdf={pdf_path}",
    "--no-pdf-header-footer",
    "file:///" + html_path.replace("\\", "/"),
]
result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
print("Edge exit code:", result.returncode)
if result.stdout:
    print(result.stdout)
if result.stderr:
    print(result.stderr)
print("PDF written:", pdf_path, "exists:", os.path.exists(pdf_path))
