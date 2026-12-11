# EPS Vision V5 — final research and evaluation

## Training counts and approach
- 7,777 original training samples (component annotation crops, photos and negative regions, not 7,777 distinct physical devices), 10,607 views including augmentations.
- 1,562 learned reference vectors selected from originals. The supervised classifier mixes the new logistic-regression head with 20% of the old head's logits, and 45% reference-bank probabilities; these settings were chosen on validation data.
- 1,020 new original overhead RGB training photographs, 220 SMD negatives, 54 Commons sample crops and 149 curated product-image records (includes the earlier V4 supplement). 21 visual families plus Other. New tantalum photographs were labelled Other rather than treated as a reliable type.
- 199 visually reviewed supplementary manifest rows (including 25 reference-only rows, validation/test rows and multiple crops of some photographed objects).
- A separate learned potentiometer package head: 188 held-out crops, 175 of 177 confident subtype outputs correct. One additional attempted ceramic-subtype head was not deployed because the test split was too small. Broad ceramic/film/electrolytic families are still separate.
- Album rows from different views of the same explicitly identified Commons specimen stayed together. A complete cross-source physical-device/duplicate audit was not possible.

## Final V5 vs original V4, common held-out image crops
| Evaluation | V4 | V5 |
|---|---:|---:|
| All 1,437 crops, top-1 accuracy | 85.5% (1229/1437) | 97.4% (1400/1437) |
| Incorrect accepted supported labels | 111 | 9 |
| Correct accepted known items / known total (recall) | 801/947 (84.6%) | 896/947 (94.6%) |
| Accepted supported labels correct (precision) | 801/912 (87.8%) | 896/905 (99.0%) |
| New overhead colour sequence, top-1 accuracy | 242/294 | 291/294 |
| Unsupported SMD crop false labels (120 examples) | 64 | 1 |
| New product/Commons crop test, top-1 correct | 23/29 | 26/29 |
| Full single-part recognition (same 29 photos), correct | 23/29 | 25/29 |
| Full single-part recognition, incorrect | 5/29 | 1/29 |
| Full single-part recognition, rejected/missed | 1/29 | 3/29 |

Crops bypass object localisation. Full single-part tests include the app's foreground selection and multiple crop views. Overhead RGB pictures use held-out sequence blocks, but may show the same component on separate occasions; not independent physical device tests. Product archives may contain duplicates across sources. The SMD benchmark only measures rejection, not SMD recognition. The small curated photo test is exploratory. Some classes are absent from the original test split, especially inductors.

## Full multi-object scene checks
On the same 36 prior bright-background annotated photographs (102 supported ground-truth components), V5 identified 87 correctly, with 3 incorrect accepted labels in each multi-part mode; V4 correctly identified 85, with 9 incorrect accepted labels. This is a manual centre/overlap matching metric, not standard mAP; the unchanged localiser may have trained on the underlying dataset. These are not live breadboard tests. Blank white frame, simple wire and dot-grid synthetic negative checks produced no supported labels in all three modes. The included six single-part examples and multi-scene smoke test passed.

## Dedicated external inductor stress test
Six visually checked individual crops from four Commons photographs, deliberately not in the training manifest (cropping may omit some of the wire). V4 recognised 2/6 correctly, rejected three and called one bead inductor a ceramic capacitor. First V5 round recognised 1/6; the final extra training round recognised 2/6, rejected three, and still misidentified the bead inductor. This test was repeated after adding more independent training images; it is a development stress test, not an unbiased test of inductors. See inductor_external_test.json for each result and exact source.
**Inductor generalisation remains weak**, particularly bead-shaped packages, unusual copper coils and toroids. More photographs of the group's actual inductors (independent specimens at different angles) are needed. Do not use visual guesses as evidence of electrical identity.

## What the files contain
- 6 labelled photo atlases, comprising 186 ElectroCom/overhead photos plus four Commons inductor photos with provenance. These demonstrate source variation; the atlas sampler is separate from the exact training sampler.
- training_image_manifest.csv.gz: every original/augmented item, split, source archive, path and crop.
- v5_curated_manifest.json: separate human-reviewed supplementary selections (train/valid/test/reference-only).
- heldout_crop_predictions.csv: per-crop probabilities and accepted-label flags.
- training_report_v5.json: final aggregate and class-level metrics.
- round1_training_report.json: first V5 candidate results before targeted extra image round.
- end_to_end_evaluation_v5.json: individual single/multi-part detection evaluations.
- package_heads_report.json: secondary visual subtype head measurements.
- Component_package_research.md: detailed physical package knowledge, dimensions/terminal arrangement, angles, lookalikes and manufacturer links.
- additional_researched_image_sources.json: second targeted Commons download source records.
- MODEL_NOTICE.txt and atlas_photo_manifest.json: provenance and credits.

The included app contains the actual learned classifier and reference bank, plus frozen DINOv2 neural encoder and unchanged object-location proposal network. It does not perform inference on the ESP32 itself or retain user camera images. The app cannot establish electrical value, true pin map or polarity simply by looking. It has not yet been tested with the group's webcam or ESP32 camera.
