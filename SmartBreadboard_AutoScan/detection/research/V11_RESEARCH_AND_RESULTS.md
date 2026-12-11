# EPS Smart Breadboard V11 — training and validation
7 December 2026

## Method and actual research data

The system uses a frozen DINOv2-small quantized visual feature encoder and the existing CircuitCoach ONNX neural locator. V11 **actually fits new supervised models**: a family recognition head, learned component/background head and separate shape/colour classifier. It constructs a 2,442-example visual embedding bank for nearest-reference comparison. The frozen encoder and locator are not retrained. Runtime is local on a Windows PC, while the XIAO ESP32-S3 Sense with OV5640 autofocus operates as a USB camera.

The user does not have to run the training script or tag examples to begin. A trained weight file is supplied and local correction memory remains optional.

| Data | Views across training and validation |
|---|---:|
| Chand published 224×224 RGB photographs | 1,734 |
| Chand perspective/orientation and camera degradation simulations | 291 |
| Curated Commons isolated/mounted component and background crops | 139 |
| Degradation simulation of Commons crops | 139 |
| Previously attributed component atlas crops | 186 |
| Degradation simulation of prior atlas | 186 |
| Previously annotated mounted component crops | 81 |
| Degradation simulation of prior mounted crops | 81 |
| Procedural component bodies on simulated breadboards | 2,400 |
| Additional degraded crops of those same synthetic bodies | 2,400 |
| Synthetic background and wires | 320 |
| **Total views** | **7,957** |

- 6,724 training views, 1,233 held-out views; not independent physical component specimens. The 1,734 Chand images are an existing public dataset previously used in the V5 classifier. They are new to the V11 adaptation fit, not new independent photography. Colour archive is 224×224; grayscale copies were not counted a second time. Labels: 578 original images each of electrolytic capacitor, rotary potentiometer, and TO-220 regulator/package. Holdout is the last 100 sequential views per class; physical specimen identity is unavailable, so adjacent views can be related.
- 64 actual attributed Commons source photo files, including empty and populated breadboards, reshot or side/top views of through-hole parts and uncommon packages. Seven filenames also occur in a prior V5 manifest. 139 annotated regions or single-component images include real negatives; several photos include the same specimens and the two photoresistor arrays are kept together in training. Some isolated photos include leads/context or a mounted package; exact class is visual/source-based. Dataset held-out views are not a statistically independent camera corpus.
- 2,400 procedural mounted bodies are 100 per visual family. Colour, size, orientation, aspect, pitch, shadows, wire backgrounds and brightness vary. Additional perspective/orientation and blur, noise and JPEG simulations exercise small body crops; they do not represent 2,400 additional photographs. Synthetic validation uses separate random scene groups.
- Full per-view split provenance: V11_sample_manifest.csv.gz. Source filenames and licenses: v11_photos/manifest.json and Chand_image_ids.json. Contact sheets V11_atlas_*.jpg show actual source photographs. Raw Commons files are included. For compactness the 51 MB Chand original archive is not redistributed; the optional training/fetch_chand.py can reproduce it with the source URLs. SHA-256 and source license are recorded below.
- Classes include 21 prior visual categories and three additional categories: DIP switch, crystal/resonator, and resistor network. Other/background is the 25th class, not a component. New classes without substantial actual photographs rely heavily on procedural bodies; they need real-world verification.

## Recognition test, distinct from locating components

Fitted ensemble:
- 72% new supervised DINOv2 head, 12% prior camera adaptation head, 7% independent shape/colour classifier (histograms, aspect, edges, local texture), 9% nearest-reference comparison.
- A separate binary learned objectness model rejects likely background.
- Held-out crop top-1: 1,035/1,233 = **83.9%**. Binary objectness accuracy: **99.0%** over the same mixture. These are scores for crops whose locations are already known.
- Paired V10 runtime crop probabilities (combines old base, board, and camera heads) versus V11, restricted to 1,139 common-class validation views: 776/1,139 = 68.1% vs 956/1,139 = 83.9%.
- On the small original Commons subset (29 common-class crops, including background) V10 24/29, V11 23/29. On 19 common-class degraded mounted/blank crops, V10 12/19 and V11 15/19. The gain on pooled data is driven in substantial part by simulated views and related Chand views. The results do not show a universal improvement on all actual photographs.
- Class weakness examples: thermistor 19/36, inductor 21/34 and LED 23/34 on their mixed validation subsets. Some classes have very few real held-out crops. Do not interpret these proportions as confidence for individual detections.
- Reproducible training: Python 3.12 with NumPy, Pillow, scipy, scikit-learn and ONNX Runtime; from package root run `python training/fetch_chand.py DATA_DIRECTORY`, then `python training/train_v11.py DATA_DIRECTORY`. Normal detection does not download anything or run training. Training requires several minutes on a desktop CPU.

## Detection and camera design

1. The OV5640 captures a JPEG still at up to 2560×1920, with optional burst (1–5). Rank the frames via nine regions of native-pixel sharpness, clipping and exposure; choose one frame. Upsampling cannot recover lost detail.
2. Estimate local background and grid period from that populated frame. A detected substantial board boundary adds a padded union-of-boxes search area; the manual ROI overrides it if the automatic boundary is incomplete. A separate colour-space/local contrast proposer provides candidates beyond the original neural locator. Overlapping native-resolution wide and fine tiles plus targeted smaller recovery tiles look for parts. Automated skew correction can scan a second straightened view.
3. Screen with tight and contextual body crops, then compare plausible regions with rotated and contrast-adjusted views, learned objectness, old and new family heads and reference vectors. Fuse probabilities rather than selecting the maximum score from unrelated views. Conflicting evidence may remain uncertain. Near-duplicate proposals are suppressed. Dark-board brightness masks and more conservative review rules reduce false review clutter. Review list is bounded in crowded images; the status reports omitted low-priority regions. The app can use a tighter ROI or manual tag for missed bodies.
4. Protocol 4 firmware begins continuous AF on a steady scene with AFSTART without waiting 5 seconds to poll lens state. Once started, normal preview does not rerun a blocking autofocus cycle at each movement. A manual Focus now command remains available; snapshot checks the sensor AF status. Delivered preview FPS may still be limited by sensor exposure, USB throughput, resolution and hardware. No actual module was flashed here.
5. Optional user corrections are stored locally as labels and feature embeddings. No raw capture saved automatically. Visual memory assists repeated appearances but cannot guarantee new localization or discover electrical connectivity.

## Practical validation required

A camera cannot reliably recognize a part hidden by wires, indistinct from another package, out of focus or just a few pixels in size. These limitations matter more than enlarging the model library. Mount the actual camera parallel to the board and close enough to focus while filling the image, use diffuse light and use Maximum accuracy with 5 MP snapshots. Verify on real OV5640 images from multiple layouts with manually recorded ground truth, including blue and beige resistors, black and glass diodes, lit/unlit LEDs, capacitor subtypes, and unsupported parts/background. Report detection precision and recall separately from classification on already localized crops. No claimed 100% accuracy or hardware FPS. No verified schematic, polarity, resistance, or pin connectivity.

## Sources and reproducibility

- Chand et al., A Low-Resolution Used Electronic Parts Image Dataset for Sorting Application, Data 2023: https://doi.org/10.3390/data8010020 ; CC0 data https://github.com/praneelchand10/Electronics-Parts-Dataset.
- Commons photo pages, license and creator per file: v11_photos/manifest.json. Images and derivative contact sheets retain respective image licensing.
- Prior ElectroCom61, CC BY 4.0: https://data.mendeley.com/datasets/6scy6h8sjz/2.
- DINOv2: https://github.com/facebookresearch/dinov2. CircuitCoach: https://huggingface.co/JatheelMHD/circuitcoach-yolo26n. SAHI: https://arxiv.org/abs/2202.06934.
- Camera and OV5640: https://wiki.seeedstudio.com/xiao_esp32s3_camera_usage/ and https://github.com/espressif/esp32-camera .

Chand archive SHA-256: 3b1e83fadd84ebb7be423806b85cc65b838fb1f418c7aa37bcc8e1361b62b674


## Full-scene detection replay (development, not hardware)

The actual ONNX runtime models were run over two annotated Commons breadboard photographs. One contains five beige resistors on a blue board, the other has ten selected visible annotated parts in a cluttered ATmega circuit; it may have additional unannotated parts. One-to-one matching requires IoU ≥0.25 and a correct accepted family. The lower-resolution versions were resized to 55%, lightly blurred and JPEG-compressed — not physical OV5640 photos. The same new photo annotations guided review of localization and noise, so these are development comparisons, not untouched blind tests. "Labels" counts all accepted boxes, including wrong/possibly unannotated objects; "review" counts ambiguous boxes. More labels is not more accuracy.

| Revision | Photograph / scale | Correct of annotated | Localized (any label) | Accepted labels | Review | Seconds |
|---|---|---:|---:|---:|---:|---:|
| V10 | board_03.jpg / 1 | 3/5 | 3 | 10 | 2 | 41.3 |
| V10 | board_03.jpg / 0.55 | 4/5 | 4 | 7 | 3 | 38.9 |
| V10 | board_18.jpg / 1 | 0/10 | 3 | 1 | 5 | 6.8 |
| V10 | board_18.jpg / 0.55 | 1/10 | 1 | 2 | 0 | 8.8 |
| V11 pre-boundary development | board_03.jpg / 1 | 3/5 | 3 | 8 | 2 | 68.5 |
| V11 pre-boundary development | board_03.jpg / 0.55 | 4/5 | 4 | 7 | 4 | 59.6 |
| V11 pre-boundary development | board_18.jpg / 1 | 1/10 | 1 | 15 | 2 | 39.0 |
| V11 pre-boundary development | board_18.jpg / 0.55 | 2/10 | 2 | 7 | 0 | 50.8 |
| V11 release | board_18.jpg / 1 | 2/10 | 3 | 14 | 10 | 68.1 |
| V11 release | board_18.jpg / 0.55 | 3/10 | 4 | 9 | 5 | 63.9 |


The V11 native-resolution release recovery of two annotated cluttered-board parts is an improvement over V10's zero, but misses most components and makes other incorrect or unverified detections. The photo comparison on the blue board before the final boundary change likewise does not establish a universal recall improvement. See the JSON replays for exact annotations and boxes, and the annotated images. Some release timings were under concurrent development load and are only illustrative. The shipped V11 stage remains experimental, not reliable automatic circuit verification.

All 32 host-side software tests passed, including protocol 4 mocked serial commands, foreground scanning, model shape/weights, and local tag storage. See tests/TEST_RESULTS_V11.txt. Arduino compilation/flashing, OV5640 actual preview speed and optical focus were not available for physical verification here.
