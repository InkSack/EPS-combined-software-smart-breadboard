# EPS Smart Breadboard V12
## Adaptive component-body localization and recognition
7 December 2026

### What has actually been fitted

V12 uses the existing frozen DINOv2 Small visual encoder and CircuitCoach neural proposals. It does not claim to retrain a full YOLO or DINOv2 backbone. The new supervised models are:

1. A patch-token logistic foreground and ridge box-geometry head, in `models/patch_locator_v12.npz`. It proposes small component bodies at native-scale overlapping tiles, independent of the old locator's class proposals.
2. A new 25-class multinomial logistic classifier (24 visual families plus background), binary background/objectness head and two lookalike specialist classifiers in `models/ensemble_v12.npz`.
3. Specialist groups: Diode, Fuse, Resistor, Inductor, Thermistor; and LED, Ceramic capacitor, Film capacitor, Electrolytic capacitor, Photoresistor. The respective specialist is applied only when both competing top classes are in the same group and combined group mass exceeds 0.60. It redistributes group evidence, rather than adding confidence. The global classifier blends V11 45%, new head 55%; objectness blends V11 65%, V12 35%. 2,347 added training feature vectors are supplied; they were used to fit the classifiers, with 2,442 previous V11 reference vectors for rehearsal. No user-side training is necessary.
4. Regular-hole masking removes only small neutral dark regions with repeated neighboring pitch and orthogonal support. The detector continues to use contrast, colour, original locator proposals, native-scale overlapping tiles and a learned body search. Some parts still overlap or resemble holes; masking cannot make all bodies observable.
5. Adaptive verification accepts only adequate mean score, objectness, separation from the runner-up and voting consistency. Up to two additional rounds (three crop transformations each) are attempted on plausible ambiguous candidates. No maximum-over-retries score is substituted for the average. Deep scanning is bounded and cancellable. If evidence remains below the chosen Match floor, retain sufficiently supported amber review regions; very weak regions may be omitted. Visual memory matches are separately identified as remembered tags, not calibrated classifier scores.

### Dataset audit and counts

| Material | Total crop views | Training | Held out |
|---|---:|---:|---:|
| ResiBee, newly collected real resistor photographs | 780 | 660 | 120 |
| MMEWaste, selected real annotated parts | 125 | 100 | 25 |
| MMEWaste, manually reviewed capacitor packages | 38 | 38 | 0 |
| Newly selected Commons photos (42 annotated crops) | 42 | 42 | 0 |
| ElectroCom61 original training-only replay | 552 | 552 | 0 |
| New simulated mounted component bodies | 920 | 800 | 120 |
| New simulated board background negatives | 180 | 155 | 25 |
| **Total** | **2,637** | **2,347** | **290** |

The counts refer to crop views, not unique physical specimens. The 985 real-photo crop views sourced during V12 include 840 used for training and 145 held-out views. Some resistor value/body folders contain many photos of related specimens. MMEWaste was sampled from 64 actual public RGB source frames downloaded with official bounding-box annotations; overlapping or ambiguous objects were excluded from the primary classifier. Filename-block grouping reduces leakage but the source lacks physical specimen IDs. The manually reviewed capacitor subset excludes groups reserved for the original V12 test. The Commons LED views share one test display arrangement; they do not establish variety across independent camera setups. A subset of Commons source images may overlap past atlas versions and the 42 crops are not asserted to be unique across all earlier releases.

The corrected ElectroCom61 archive was checked against prior training provenance. Most original image IDs were already known. 552 original-train-only annotated crops were replayed to retain coverage, not counted as newly collected independent photos. No previous ElectroCom61 test/validation samples deliberately enter this replay. Procedural mounted examples model various sizes, colours, orientations, positions, board hole pitches, leads and JPEG/blur/noise/exposure variations; they are simulations, not photos of the group's actual kit. The separate learned locator used 240 synthetic training tiles and 37 existing annotated real board tiles, plus 40 synthetic and 15 existing real held-out tiles. Its recorded training set comprises 48,246 labelled patch tokens. Some real source annotations are partial.

A separate large web-scraped collection (Electronics Components Recognition Dataset, Kaggle mdfaisal) was visually inspected and excluded: it contains illustrations, irrelevant photographs and mislabeled examples. No crops from that collection were used. More images are only helpful if the annotations are reliable.

### Paired final classifier replay
Same held-out views around known component locations; proposed regions and confidence gating not included in this top-1 metric.

| Subset | V11 | V12 final |
|---|---:|---:|
| New MMEWaste crops | 4/25 | 14/25 |
| New ResiBee crops | 120/120 | 120/120 |
| Simulated mounted components | 97/120 | 97/120 |
| Simulated board negatives | 25/25 | 25/25 |
| **Combined** | **246/290 (84.8%)** | **256/290 (88.3%)** |

Resistor views dominate the real subset. The result must not be cited as 88.3% accuracy of a populated breadboard or of the OV5640 camera. MMEWaste is loose waste parts; sources are geographically and optically different from the group's board. The held-out test is small and not an independent prospective field trial. The LED subset remained weak (V11 4/5, V12 3/5, simulated crops only); diode 5/8 unchanged, fuse 3/5 to 4/5, inductor 3/13 to 8/13. These tiny numbers are not a statistically reliable improvement across all classes. The additional photo specialist examples are training-only. See `V12_final_crop_evaluation.json` for counts for all classes.

### Body localization evaluation

On 15 previously held-out real board tiles, the new body head provided a proposed box covering 28 of 32 annotated bodies at intersection-over-union (IoU) >= 0.30. On 40 simulated tiles it covered 209/324. These are proposal recall, not final accepted-component recall. The real tile annotations are incomplete and the head emitted 266 proposals over those 15 tiles; false-positive precision cannot be reliably estimated from those annotations. The body model can find candidates the earlier classifier had never seen, but many still require rejection or confirmation.

### Real photo attribution and reproducibility

- MMEWaste, Ma Wanqi and Jiang Yu, 2025, https://doi.org/10.5281/zenodo.17239217, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Adaptations: selected RGB frames, resized images and annotated crops, and manually reviewed visual package subtype labels. Acknowledge the dataset creators in project reports; the authors recommend contacting them if using the dataset in a scientific paper.
- ResiBee Resistors Dataset (cropped), Lorenzo Arrigoni, https://www.kaggle.com/datasets/lorenzoarrigoni/resibee-resistors-dataset-cropped ; dataset card declares Apache-2.0. Cropped examples used as labelled views. The original archives are not redistributed; see source dataset for original provenance and licence.
- ElectroCom61 corrected split, https://www.kaggle.com/datasets/diyarwala/electrocom61-corrected-split ; original source attribution retained in prior research/atlas manifests, CC BY 4.0 declared by dataset card. Replay count is explicitly not new independent photography.
- Wikimedia Commons original author/title/source/license links and crop boxes: `V12_targeted_sources.json`. Image crop transformations are disclosed. Attribution for each image applies individually; CC BY-SA crops retain their respective share-alike licences. Prior source metadata remains intact.
- Contact sheets `V12_atlas_new_samples.jpg` and `V12_atlas_targeted_samples.jpg` display actual new examples and separately labelled simulations. First sheet also shows reused ElectroCom crops.
- `V12_sample_manifest.csv.gz` and `V12_targeted_manifest.csv` record the material and train/test groups; `V12_training.json` records the original fit before targeted specialist update; `V12_targeted_training.json` records refit; `V12_final_crop_evaluation.json` is the final-weight paired crop test. The procedural generation and fitting scripts are in `training/`; they are not needed for detection. The complete original public datasets are not bundled due to archive size. On the research host, ONNX execution used the existing native runtime helper; standard Windows app uses the bundled model files through ONNX Runtime CPU.
- DINOv2 and original locator license/attribution remain documented in MODEL_NOTICE.txt and MODEL_LICENSE files.

### Deployment notes

- Camera firmware is unchanged from V11 protocol 4. If the camera already works, do not reflash. Windows detection requires a 64-bit Python 3.12 environment and the dependencies from requirements.txt; START_Windows.bat sets up a separate environment if necessary. This was exercised on the research host using the actual bundled models. The physical OV5640 and Windows GUI have not been tested on the group's computer.
- Deep scan is slower than V11: each candidate may be classified from many views. The progress bar and Cancel Scan remain available. Start at 55% match floor (not calibrated probability). Raising the floor cannot improve the underlying information and might cause more unknown boxes. Unresolved parts can be tagged and remembered locally or photographed closer with better lighting.
- A working automatic schematic requires separate validation of leads, pin mapping, board connectivity and electrical values. A visual family label is not electrical evidence. No algorithm can promise 100% recognition of tiny/hidden or visually identical components without sufficient image detail or other measurements.


### Inspection files
Open `V12_photo_library/PHOTO_LIBRARY.html` in any browser to inspect the 985 selected real photographic crops by family or training/test split. These are small, attributed copies for inspection; original archive images and exact source IDs are recorded in the CSV manifests. The photos are heavily imbalanced (837 of the 985 are resistors). This is why pooled test figures cannot establish similar accuracy for LEDs, fuses or capacitor variants.

### End-to-end whole-board replay (limited, difficult scene)
Board_18 is a previously known partially annotated crowded board, with ten reference component body boxes. Matching uses one-to-one IoU >= 0.25. It is a development replay, not an independent accuracy test.

| Test | Localized of 10 | Correctly accepted of 10 | Runtime on research host |
|---|---:|---:|---:|
| V11, reduced/resampled and JPEG degraded | 4 | 3 | 63.9 s |
| V12 final, same reduced input | 6 | 3 | 128.3 s |
| V11, original resolution | 3 | 2 | 68.1 s |
| V12 intermediate before the final specialist refit, original resolution | 7 | 2 | 113.7 s |

Final V12 locates two additional annotated parts at the reduced scale but does not increase the correctly accepted count in this difficult board. Three annotated bodies (electrolytic capacitor, DIP IC, LED) were localized but remained review items; the correctly accepted examples were three resistors. The full-resolution intermediate run localized four additional annotated bodies but still had wrong labels. Additional unannotated boxes cannot be reliably scored as false positives due to incomplete truth. Thus the experiment supports improved localization, not a claim that complete-board recognition has been solved. The final reduced-input replay is recorded in `V12_final_board_replay.json`; `V12_board_replay.json` contains intermediate model results. Native camera image quality and group-specific part variation remain to be measured. Deep mode reached the 320 candidate-region cap; a tighter scan area or clearer close-up still helps.

Software checks: 38 passing unit tests (see tests/TEST_RESULTS_V12.txt), model head shape/finiteness checks and actual neural inference on the research host. The package has not been run on the user's own Windows computer or physically connected to their camera.
