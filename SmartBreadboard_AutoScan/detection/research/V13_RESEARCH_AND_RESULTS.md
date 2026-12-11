# EPS Smart Breadboard V13 — board geometry and context adaptation
8 December 2026

## Design and implementation

This release builds on V12, with the same XIAO ESP32-S3 Sense protocol-4 USB camera and OV5640 autofocus firmware. Image capture and live settings remain on the camera; the detailed neural recognition runs on the host computer. No cloud inference and no required empty-board capture or user-side model training.

### Board-aware vision

Rather than interpreting every dark rectangle as a component, the new `board_map.py` searches for small observed apertures, an approximately orthogonal pair of grid directions, repeated nearest-neighbor pitch, and connected groups of jointly supported grid nodes. Several minimum-aperture sizes are tried if noise dominates. Narrow, long, near-parallel opposite-colour rail markings are accepted only when both are supported, and possible centre gaps are inferred from regularly spaced visible rows. The overlay distinguishes these from component boxes. This is a visual grid, not a circuit netlist.

The optional empty-board reference checks aspect, grid scale, small translation and overlap. A compatible reference can support additional candidates only if a similar small, neutral aperture is actually visible in the current image; it does not generate a mask for every expected or occluded hole. An incompatible reference or weak current lattice is ignored. The image is never subtracted from itself, and a reference is never used to erase larger component bodies. Morphological proposals use the structural pixel mask; highly supported locator proposals survive for neural verification. The classifier sees the original, unmodified crops. If mapping fails, the existing detection pipeline continues without new suppression. The grid trace display and filtering can be toggled separately.

Resources informing the design: Sabrina Shemet, MIT, Automated Identification of Errors in Breadboarded Circuits (https://web.mit.edu/sqshemet/Public/uap/report.pdf), which discusses distinguishing board texture from component/wire bodies; the established DINOv2 feature encoder (https://github.com/facebookresearch/dinov2); small-object tiled inference (https://arxiv.org/abs/2202.06934). The implementation is new project code, not a claim that those systems have been reproduced.

## New photographed data and actual fitting

The public photo search retrieved 136 source images over two searches (95 plus 41). Photos were inspected, class checked, cropped to visible bodies and filtered for irrelevant subjects, diagrams and awkward crops. 54 accepted real-photo crops from 39 source files are bundled with source URLs, author names, licence and crop coordinates. This includes 30 first-stage crops and 24 targeted crops, not 54 unique physical specimens. Source-series grouping keeps related angles together. New real examples cover glass and metal/axial diodes, clear/coloured LEDs, film/ceramic/electrolytic capacitors, cartridge fuses, TO-92 parts, buttons and display packages. The existing 985 V12 photos, prior atlas and training provenance are retained.

Further source research inspected ParsaVictor's PCB classifier archive (https://huggingface.co/datasets/ParsaVictor/pcb-component-classifier, MIT licence); the randomly inspected class montage was mainly tiny surface-mount soldered devices, and some related views were near duplicates. It was not used for training or bundled. Its hardware domain differs markedly from through-hole breadboard components. A larger unverified PCB image collection would not solve this domain problem. Additional independent in-kit photos from different specimens, backgrounds and mounted orientations are still needed to establish real accuracy.

The frozen DINOv2 encoder and existing locator are retained, not retrained end to end. A new 25-way multinomial supervised classifier and binary objectness head were fitted using 977 new training feature vectors and 4,789 previous training-only rehearsal vectors. It blends 35% new class evidence into the existing V12 ensemble and 40% new objectness evidence. The procedure uses real crops, camera degradations, existing training views, broader mounted context and deliberately dense simulated mounted scenes/negative patches.

| Source | Total views | Notes |
|---|---:|---|
| Newly attributed photographed crops | 30 | 22 training, 8 source-group test |
| Camera-degraded variants of these | 66 | Training only |
| V12 original real photo replay | 90 | Prior training only |
| V12 degraded real replay | 90 | Training only |
| Existing mounted real photos and background crops | 67 | Prior training only |
| Existing mounted degraded and wider context | 134 | Training only |
| Simulated densely mounted parts | 400 | 328 train, 72 test |
| Simulated board-only patches | 210 | 180 train, 30 test |
| Earlier held-out real-photo test | 145 | Test only |
| **Total** | **1,232** | **977 train, 255 test** |

A separate targeted fitting experiment used 282 additional training views and 175 held-out views, including 24 new difficult-family photos (19 train, 5 test), 57 corrupted training views, 175 known-empty-grid background crops (150 train, 25 held-out), 56 real rail negative patches, and the same 145 previous real test crops. Those original empty-board photographs were already in earlier research, so the new crops are not independent new source frames. The targeted candidate produced no aggregate improvement (161/175 V13 base vs 161/175 candidate) and is **not activated**. Its weights, manifests and test comparison remain available for research. The default V13 uses the first-stage fitted head only.

Note: the exact pooled targeted totals are calculated in V13_targeted_training.json. Original library V12 test images were never fitted by V13; the repeated evaluation does not represent an independent blinded production benchmark. The new grouped test sets are small. Simulated camera degradations approximate, but cannot reproduce, all OV5640 conditions.

## Results and limitations

### Classifier replay, known body crops

| Source | V12 | V13 default |
|---|---:|---:|
| Previous real held-out crops | 131/145 (90.3%) | 134/145 (92.4%) |
| New photo group test | 5/8 | 5/8 |
| New simulated mounted test | 41/72 | 41/72 |
| New simulated background test | 30/30 | 30/30 |

These figures are top-1 on already cropped regions, not end-to-end detection accuracy, and not calibrated confidence. The 145-crop set is highly resistor-heavy, so it does not establish equal accuracy across classes. The earlier V12 published figure used a different runtime/evaluation route; compare the paired V12/V13 runs here. No claim of 92.4% complete-board accuracy.

### Actual grid replay

The mapper found a coherent visible grid on 11 of 12 prior research board photos, with 0 to 632 observed candidate apertures depending on image. Four photos yielded paired rail markings, and multiple photos yielded possible gap traces. The dark blue board did not map and falls back. An occasional misidentified aperture or missed rail is possible; these are not fully annotated hole-level ground truth.

On these same 12 images, the raw duplicate-bearing morphology proposals decreased from 9,150 to 7,201 (21.3% fewer); on the six known empty-board training photos the reduction was 1,803 to 1,159. Of the 52 annotated non-background component body boxes, none was classified entirely as board-only by the direct geometry gate. This does not imply every body was localized or that all false-positive labels were removed; neural proposals and review still operate. Inspect `V13_atlas_grid_examples.jpg` and `V13_grid_replay.json` for examples and per-image outcomes.

### Difficult real populated board replay

Prior partially annotated board_18, downscaled to 55%, Gaussian blur and JPEG degradation; same source and IoU >= 0.25 one-to-one matching method as V12. This is a development scene, not an independent test.

| Version | Localized among 10 annotated boxes | Correct accepted among 10 |
|---|---:|---:|
| V12 final | 6 | 3 |
| V13 | 7 | 3 |

V13 maps 99 observed aperture candidates at this degraded scale. One additional annotated component is located for review, not confidently identified. The correct accepted parts remain three resistors. The difficult board still reaches the proposal cap, and some true parts are missed or assigned wrong candidates; annotations are incomplete, so total false positives cannot be measured from this replay. Detailed runtime was around 137 seconds on the research host. Do not claim a faster full scan. Camera preview is separate and unchanged; the user can toggle geometry/adjust lighting and focus.

## Installation, reproducibility and inspection

Use START_Windows.bat; all models are bundled. No reflash required for already working V11/V12 protocol 4. See QUICK_START.txt. The app uses the default pretrained V13 model, and optional local tags remain available. No user tagging is required.

- `V13_PHOTO_LIBRARY.html`: browse actual new photos, author/licence/source links and splits, with a link to prior V12 gallery.
- `V13_photo_library/manifest.json`, `V13_targeted_library/manifest.json`: precise provenance and crop boxes.
- `V13_training.json`, `V13_targeted_training.json`, associated sample manifests: quantitative experiments.
- `V13_board_replay.json`, `V13_test_board_18_0.55.jpg`, `V13_grid_replay.json`: actual development replays.
- `training/curate_v13.py`, `training/train_v13.py`, `training/fit_v13_targeted.py`: research tools; no required runtime training. They use downloaded input archives or photos as documented. Large unselected source archives are not bundled.
- `models/ensemble_v13.npz`: fitted context classifier, background head and training-only feature bank. `models/ensemble_v13_targeted_candidate.npz`: inactive experiment.
- `tests/TEST_RESULTS_V13.txt`: automated test results.

The physical USB camera, autofocus lens, actual group component kit and Windows GUI have not been tested here. The algorithm requires clear close-up geometry; camera calibration and user-side verification remain necessary. Electrical identity, stored values, pin association, polarity, rail continuity and schematic reconstruction require further evidence. Local optional tag and export storage should also be reflected in the group's DMP if enabled.

