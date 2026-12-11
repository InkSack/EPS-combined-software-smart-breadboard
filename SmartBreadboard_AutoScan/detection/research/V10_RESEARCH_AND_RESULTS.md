# V10: single-snapshot detection, camera adaptation, and verification
7 December 2026 — EPS Smart Breadboard

## Why the previous version struggled
A whole breadboard captured in 1600×1200 may give only a handful of effective pixels per body after a full-frame detector resizes to 640 × 640. Reduction, lens blur, JPEG artifacts, exposure, clutter, shadows and overlapping leads all affect recognition. A crop classifier can correctly name a single large part but cannot locate all of the tiny parts. A high-quality internet photograph provides more usable visual evidence. The issue requires both optical improvement and small-object localization.

## New offline training (completed)
The new head uses the included quantized DINOv2 encoder with supervised logistic-regression family and binary objectness (component/background) heads. It learns from real photo crops plus simulated captured views. The 1,949 examples/views are not 1,949 independently photographed objects.

| Source | Views across train and validation |
|---|---:|
| Real atlas crops | 186 |
| Simulated degradation of atlas crops | 186 |
| Real mounted component crops | 81 |
| Simulated degradation of mounted crops | 243 |
| Synthetic mounted components | 450 |
| Simulated degradation of synthetic mounted crops | 450 |
| Synthetic background examples | 275 |
| Real-background crops with degradation | 78 |
| Total | 1,949 |

75 synthetic board configurations were produced (65 training, 10 holdout), using varied placement/pitch, multiple package sprites, wiring, contrast and rotations. Simulated camera views include reduced body resolution (8–30px short side), JPEG compression, brightness/contrast/color adjustments, blur and noise. These are explicitly simulations, not new physical-camera images. Original actual photographs and attributed source sheets are in this folder. New adaptation holdout comprises separated atlas groups and synthetic scenes; the older encoder/classifier might have encountered some of the older source images. 1,743 training views; 206 validation views. Top-1 family accuracy 158/206 = 76.7%; binary objectness accuracy 202/206 = 98.1%. Class imbalance persists: e.g. thermistor only 8 training views versus 240 resistor views; rare-class conclusions are limited. This is not a whole-board score or physical ESP32 accuracy. The trained weight file is included. No user training is required.

## Development photo comparison
These tests run the actual included ONNX models on CPU, not a mock detector. Times depend on machine load. EEG is an attributed development photo that was previously used for V9 comparison, not used as new V10 adaptation training. It is not an untouched blind test.

| Input | Size | V10 tiles | Accepted / amber | Visual inspection |
|---|---:|---:|---:|---|
| EEG full, tilted | 1275×1700 | 120 | 14 / 13 | 12 plausible correct family labels (eight resistors, two DIP ICs, one potentiometer, one electrolytic capacitor); two incorrect ceramic capacitor labels (printed rail symbol and PCB screw hole). Several real bodies are missing or uncertain. |
| EEG rectified crop | 900×260 | 9 | 7 / 3 | Five resistor labels, one electrolytic capacitor and one DIP IC. Some other visible parts missed or uncertain. |
| Same crop degraded (simulated camera) | 600×173 | 8 | 5 / 7 | Three resistors and two DIP ICs accepted; multiple missed/uncertain parts. |
| Included component montage degraded | 640×640 | 26 | 8 / 1 | Multiple accepted labels, including capacitor and push button; some erroneous or duplicate labels. This is not a populated board. |

The version 9 full EEG scan yielded only a false label. V10 detects multiple visible parts in this difficult example, but still misses some and has false positives. The auto-skew view identifies the main grid rotation at +33.5°; an original pass and a straightened pass are merged. The photographic comparison demonstrates the effect of pixel detail and orientation, not a statistically defensible accuracy improvement on the user's hardware. The reduction/blur simulation specifically demonstrates that sensor-quality limitations remain.

Annotated pictures: V10_test_eeg.jpg, V10_test_eeg_rectified_input.jpg, V10_test_eeg_simulated_camera.jpg, V10_test_test_scene_2.jpg. Green boxes are automated accepted labels, amber are uncertain proposals, not ground truth. Original unannotated image and licenses in board_photos/. Raw development replay is in V10_scene_replay.txt.

## Next hardware verification
- Test the actual MJY50AF module with 5MP and 1600×1200, same camera/board height and lighting. Confirm USB framing, autofocus statuses, exposure changes and actual preview fps. Seeed's standalone OV5640 AF module supports autofocus; bundled fixed-focus OV5640 does not.
- Use an unpowered populated breadboard with a known inventory. Count true positives, false positives and missed components separately per component class and photograph. Measure precision = true positives/(true positives+false positives), recall = true positives/(true positives+missed parts). Use multiple board layouts, lighting conditions and physical specimens. Keep an untouched set for final test.
- Include components not previously represented and wires as negative examples. Optional user correction memory assists recurring examples, not new model fit. Keep separate evaluation records from any future training.
- If the image is too low detail to distinguish a resistor from diode or read its markings, reduce the field of view, improve light and focus, or use multiple closeups. Upscaling is not new physical information.
- Detection is not verified schematic reconstruction. Pin positions, leads, polarities, values and wiring require additional methods.

## Technical references
Seeed camera usage: https://wiki.seeedstudio.com/xiao_esp32s3_camera_usage/ (high-resolution autofocus, thermal caution).
Espressif sensor interface: https://github.com/espressif/esp32-camera/blob/master/driver/include/sensor.h
SAHI tiling study: https://arxiv.org/abs/2202.06934 (motivates overlapping inference tiles).
DINOv2: https://github.com/facebookresearch/dinov2
CircuitCoach: https://huggingface.co/JatheelMHD/circuitcoach-yolo26n
Photo sources and permissions in atlas_photo_manifest.json and board_photos/SOURCES.md.
