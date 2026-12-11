# EPS Smart Breadboard V14 — selective visual intelligence and grid separation
8 December 2026

## Release scope

This is a complete detection application built on V13.1. All older working neural models, localization heads, UI controls, camera firmware, AF, camera calibration, 5 MP capture, live preview, image import, six camera orientation options, Deep scan, grid overlay/export and opt-in visual correction memory remain included. The existing model still recognizes 24 component families plus Other; no manual training step is required.

New: independent visual-cue classifiers and a balanced visual prototype library; dark/large-aperture tracing and bounded faint-aperture recovery; tiered crop verification; multi-view agreement for saved tags. No prediction is proof of electrical type, connection, polarity or rating.

## New photo library and training process

262 manually reviewed real photographic crops from 61 source photographs/frames. These are not 262 independent physical components. The original labels of some MMEWaste frames were inconsistent with visually observable packages: e.g. a labelled diode crop contained a LED or TO-220 package. We selected only recognizable crops and manually reassigned visible families. MMEWaste data CC BY 4.0, Ma Wanqi and Yu Jiang, DOI https://doi.org/10.5281/zenodo.17239217. Wikimedia Commons sources are individually attributed in `V14_photo_library/manifest.json`, with original page links and licenses. Crops retain the original applicable license, including share-alike terms. Prior archives and documentation remain in the package.

New photo split: 233 train crops, 29 source-group heldout crops. The MMEWaste capture-prefix split is a development split: individual physical specimen identities are unavailable, so physical specimen independence is not established, and some images may contain the same part from another angle. Prior V12 photo test groups and older V11/V13 validation/test sources are not used in fitting or prototypes. The older MMEWaste dataset may share physical specimens across versions. Exact per-source splits and labels are in the manifest. The six group evaluations overlap; their sample sizes must not be added to make an overall accuracy claim.

The training set includes 2,667 views (new and prior training photo crops, augmented views and explicitly simulated mounted views) and evaluation has 328 unique views across overlapping groups. Weights are fitted offline; image features include hue, saturation, specular highlights, longitudinal band profile, edge orientation, local binary pattern texture, spatial histograms, aspect ratio and original shape features. A supervised classifier and diverse, size-balanced nearest-prototype bank are fitted per group. The classifier and prototype evidence must agree and pass an absolute similarity, margin and score gate. It participates only when the existing neural classifier is already choosing between two members of an enabled group and the score is not high. Only existing group probability mass is redistributed; no confidence is added artificially. Strong neural predictions are unchanged. Prototype comparisons use retained class-balanced examples, not the largest raw image count as a confidence multiplier.

| Specialist group | Real photo old shape baseline | New cue model, all real-photo test views | Selective eligible / correct | Enabled |
|---|---:|---:|---:|---|
| Diode/fuse/inductor/resistor/thermistor | 140/167 | 141/167 | 67/72 | Yes |
| LED/ceramic/electrolytic/film/photoresistor | 8/21 | 6/21 | 2/5 | No |
| DIP/socket/switch/header/network | 3/4 | 3/4 | 3/4 | No |
| Semiconductors (bridge/DIP/diode/TO-220/TO-92) | 8/23 | 13/23 | 7/11 | No |
| Controls (switch/header/potentiometer/push button/rocker) | 4/8 | 6/8 | 3/3 | No |
| Metal cans etc. (buzzer/crystal/electrolytic/fuse/inductor) | 16/25 | 17/25 | 8/8 | Yes |

These are conditional FIVE-class specialist results with the correct group known, not full-board detector accuracy. Old shape baseline is a newly fitted comparison using older shape descriptors and older training data only, not the full V13.1 neural model. Real and simulated tests have separate counts in `V14_cue_training.json`. Eligibility does not include the neural top-two gate in this standalone specialist evaluation. The promoted specialists have limited coverage and were selected using these development results; no claim of externally validated accuracy. The other four trained candidate specialists are bundled but not used for label correction by default, because the available test evidence did not justify them. Most existing recognition is still provided by V13.1 neural models.

The attempted new DINOv2 embedding training was stopped after the environment reported a runtime telemetry attempt to Microsoft. It was not bypassed, and no new DINOv2 model was trained or promoted. The independent visual models were trained using local NumPy, OpenCV, Pillow and scikit-learn features without the ONNX inference runtime. Runtime package retains the previous ONNX models and dependency for normal detection and calls its telemetry-disable function; V14's physical-camera and full ONNX scene inference could not be verified here. For data protection, use institution-approved runtime settings and do not capture people or sensitive surroundings. No automatic uploading, photo storage or model downloads are implemented by the app. No guarantee about third-party dependency behavior. Local correction memory remains explicitly opt-in and can be cleared.

## Breadboard tracing replay

Compared same 12 real attributed board images as V13.1, using independent measured geometry. Valid maps 11/12 to 12/12; total observed aperture candidates 3209 -> 3531; post-filter raw morphology proposals 7201 -> 6838. None of the 52 already annotated component bodies marked board-only. This does not imply that every traced hole is correct; there are no complete hole-level ground truths, and annotations are partial. No electrical connectivity inference. The previously unmapped dark blue board now has 96 visible aperture candidates; higher aperture coverage also occurred on one weakly mapped board. Only observed compact dark regions can enter the board mask. Lower contrast colored-board fallback uses local adaptive contrast and large aperture size; bounded second pass searches faint aperture candidates bracketed on the grid by three confirmed neighbors. It does not fill expected but occluded hole pixels. Neural input remains unmodified. See `V14_grid_replay.json` and `V14_atlas_grid_examples.jpg`.

## Processing changes

The original full-resolution multi-tile search and patch locator are retained. Each candidate gets tight, contextual and rotated crop views. When all three have a high score and strong margin, agreement with the coarse locator (if any), and strong objectness, the two redundant contrast/180-degree views are skipped. Ambiguous candidates still get those two views and the previous bounded retry rounds. The retry code averages evidence rather than selecting the largest score; repeated processing does not generate infinite increases in confidence. Speed gains depend on scene; there is no device-level latency benchmark for this release. Correction memory now requires agreement across a majority of available independent views rather than a single nearest match.

## Inspect and reproduce

- `V14_PHOTO_LIBRARY.html`: inspect all 262 new crops by class/source/split.
- `V14_photo_library/manifest.json`: per-crop attribution, original frame/coordinates, group and label.
- `V14_sample_manifest.csv`, `V14_cue_training.json`: fit data splits and test results.
- `training/train_v14_cues.py`: reproduce the optional local supervised feature training, with scikit-learn for research only. Requires the included crop libraries; no camera/user training or network fetch.
- `training/fetch_v14.py`, `training/fetch_mme_v14.py`, `training/curate_v14.py`: research acquisition/curation source scripts; optional and not called by runtime. MMEWaste fetch script expects a sparse copy of its archive containing the original ZIP central directory and low-light label byte ranges. Included curated photos are sufficient for fitted-cue reproduction. All prior license notices are retained.
- `tests/TEST_RESULTS_V14.txt`: local test suite, no real ONNX session. Physical hardware and end-to-end neural inference are not claimed tested.

The best next validation is actual overhead 5 MP captures of a small held-out board assembled from the group's own components, with visible ground-truth family counts. The more rare families need more independent specimen photos, especially fuses, LEDs and small capacitor subtypes. A visual-only classifier cannot distinguish electrically different parts with identical visible packages.
