# Draft Jira comment for KAN-1242 (Thanawan: Process 1 and Process 3)

---

Sumeth Teerapord Arsalan cc Cherry vongkomolshet
re the decision on KAN-1242: Process 1 and Process 3 done.

**Process 3 -- dataset source/licence record**

Confirmed: "CCTV" (source 1) is a public Roboflow Universe dataset, CC BY
4.0, a single external camera's publicly-shared footage (3 one-hour clips,
one day, 2022-10-04) -- not TAG ID's own camera footage. No dataset used
anywhere in this ticket comes from TAG ID's own cameras. Full source/licence
table for all 7 datasets used (name, source, licence, role) is posted here:
[link to process3_dataset_confirmation.md].

**Process 1 -- next round**

All three requested steps run.

1. Stricter false-alarm cap on validation (rounds 5, 6, cap 0.035 and 0.04):
no single threshold passes Level 1 (recall >= 70%, false-alarm rate <= 5%)
on both the test split and unseen locations at once. Every cap tight
enough to fix the false-alarm rate costs more recall on unseen locations
than on test; the only cap loose enough for unseen-location recall to
clear 70% (the original round 4, cap 0.05) leaves the false-alarm rate
over the cap on both. Round 6 (cap 0.04) is the best balance: test cleanly
passes (73.5% recall / 4.6% false alarms), unseen locations do not (64.8%
recall / 4.5% false alarms -- recall short).

2. The vehicle detector: replaced the ground-truth vehicle box with a real
detector's box (D-FINE nano, the same model already used for the
head-detector rounds, zero-shot, no extra training, COCO class
"motorbike") and re-scored round 4's already-trained model. Detection
coverage is reasonable (80-93%), but once a real detector's box replaces
the tight ground-truth crop, recall drops by roughly half and the
false-alarm rate roughly triples to quadruples, on every split (test:
75.0% to 34.2% recall, 5.3% to 17.1% false alarms; unseen locations: 72.2%
to 29.6% recall, 5.9% to 19.8% false alarms). This is a measured number
for the report's own caveat that the model has never been tested against a
real detector's output.

2b. Tried the obvious fix -- retraining on detector-box crops instead of
ground-truth crops -- and it does not fix this; recall drops further
still (test 27.4%, unseen locations 20.4%). Most likely cause: this
training set only had the one Myanmar source, not round 4's full 5-source
mix, so it lost volume/diversity along with the box style. The next
candidate fix (not yet tried) is mixing detector-box crops into the full
5-source recipe, not replacing it.

3. The elevated-view test: used "Helmet Việt Nam" as agreed, even though
its own boxes are head-level and too small to crop directly -- detected
the vehicle instead (same detector as step 2) and derived each vehicle's
label from the heads inside it. Severe failure: 40.8% recall / 27.9% false
alarms, median detected vehicle box only 23x29 pixels even at the vehicle
level. This is the clearest evidence yet that the architecture has not
been tested on, and does not work on, a genuinely elevated/overhead
viewpoint. Caveat: the vehicle-level labels here are derived from the
source's head-level boxes by position, not collected for this purpose --
worth a second pair of eyes on a sample before treating the number as
final.

**Overall: Level 1 is not met under any realistic condition tested.**
Every number in the report used ground-truth boxes, which turns out to
have been a different and easier problem than production would present.

Full write-up with every table and all run artifacts: [link to
process1_next_round.md].

**Proposed date:** the next round (mixing detector-box crops into the full
5-source recipe) is new work, not started -- proposing 3 working days from
whenever this is posted, pending Arsalan's confirmation.

---

### ภาษาไทย

Process 3: ยืนยันว่า "CCTV" เป็น dataset สาธารณะ (CC BY 4.0) ไม่ใช่กล้องของ
TAG ID เอง มีตารางที่มาและสัญญาอนุญาตของ dataset ทั้ง 7 ชุดครบแล้ว

Process 1: รันครบทั้ง 3 ขั้นตามที่ตัดสินใจไว้ สรุป: ไม่มีรอบไหนผ่าน Level 1
ได้จริงเมื่อทดสอบกับเงื่อนไขใกล้เคียงการใช้งานจริง (กล่องจาก detector จริง
หรือมุมกล้องสูง) ตัวเลขในรายงานเดิมทั้งหมดวัดจากกล่อง ground-truth ซึ่งง่าย
กว่าของจริงมาก รายละเอียดทั้งหมดอยู่ในลิงก์ที่แนบ ขอเสนอ 3 วันทำการสำหรับ
รอบถัดไป (ผสม detector-box crop เข้ากับสูตร 5 แหล่งเดิม) รอ Arsalan ยืนยัน
