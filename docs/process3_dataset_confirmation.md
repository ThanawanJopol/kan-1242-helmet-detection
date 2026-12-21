# KAN-1242 Process 3 (Thanawan): dataset source/licence record + "CCTV" confirmation

Per the decision on KAN-1242: record the source and licence of every dataset
used, and confirm that the dataset nicknamed "CCTV" in this ticket's
discussion is a public dataset, not TAG ID's own camera footage.

## Confirmation: "CCTV" is a public dataset, not TAG ID footage

**Confirmed.** "CCTV" (as used in phrases like "CCTV + CVEnvision +
negatives" and "the CCTV/Helmet4 dHash chaining exceptions") is shorthand
for **source 1** in the table below:
[`data-science-173-msp9r/motorcycle-helmet-detection`](https://universe.roboflow.com/data-science-173-msp9r/motorcycle-helmet-detection)
v2, a public Roboflow Universe dataset, **CC BY 4.0**, one external single
CCTV camera's publicly-shared footage (3 one-hour clips, one day,
2022-10-04) -- not TAG ID's own camera network. The ticket's goal statement
and the report both state this explicitly: "using public datasets only (no
internal CCTV footage)" / "**Our own CCTV footage was not used anywhere in
this round**." No dataset used anywhere in this ticket (rounds 1-10, or the
crop-and-classify rounds 1-5) comes from TAG ID's own cameras.

## Full dataset source/licence record (all used across the ticket)

| # | Dataset | Source | Licence | Role |
|---|---|---|---|---|
| 1 | "CCTV" -- `data-science-173-msp9r/motorcycle-helmet-detection` v2 | Roboflow Universe | CC BY 4.0 | helmet/head_no_helmet positives (detector rounds) |
| 2 | "CVEnvision" -- `cvenvision/bike-helmet-detection-2vdjo-nx71h` v1 | Roboflow Universe | Public Domain | helmet/head_no_helmet positives |
| 3 | "Vehicles-OpenImages" -- `roboflow-gw7yv/vehicles-openimages` v1 | Roboflow (derived from Open Images) | CC BY 4.0 | hard negatives only |
| 4 | "Helmet4" -- `helmet-detection-xy5ky/helmet-htftb` v9 | Roboflow Universe | CC BY 4.0 | positives through round 6; held out as dedicated OOD set from round 7 onward |
| 5 | "Night 2" -- `helmet-detection-jxsdu/night-2-mia9q` v3 | Roboflow Universe | CC BY 4.0 | positives, added round 9 (lighting diversity) |
| 6 | "Helmet Việt Nam" -- `do-phuc-n0yxd/helmet-viet-nam` v1 | Roboflow Universe | CC BY 4.0 | positives, added round 10 (elevated-viewpoint diversity) |
| 7 | "HELMET" (Myanmar CCTV, 2016) -- Hanhe Lin & Felix Wilhelm Siebert (2020) | [osf.io/4pwj8](https://osf.io/4pwj8/), DOI 10.17605/OSF.IO/4PWJ8 | CC BY 4.0 | crop-and-classify dataset source (vehicle-level boxes), rounds 1-5 |

Rejected candidates (downloaded/inspected, not used -- kept for the audit
trail): `motolowlight/moto-lowlight-testing` (same camera/location as
source 1, would have added duplicate-source contamination, not diversity)
and `loz-me-dat/helmet-detection-traffic` (same style/viewpoint as source
2, no new diversity).

Full per-dataset notes (image counts used, deduplication, class mapping)
are in [`KAN-1242_Report.md`](../KAN-1242_Report.md), section 2.
