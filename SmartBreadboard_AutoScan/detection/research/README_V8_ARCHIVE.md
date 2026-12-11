# EPS Smart Breadboard — Complete V8
**Standalone, pretrained visual detection application for the Seeed XIAO ESP32-S3 Sense.**

Everything needed for the application and camera sketch is in this folder. No earlier project ZIP, model import, API key or user training is required. The provided neural weights are the recovered, previously trained V5 research model (not a new training run on your actual camera); the V8 application integrates that model with the USB camera, live settings and improved snapshot workflow. Python runtime and packages are the only software prerequisites.

## 1. Start here (Windows)
1. Extract the entire ZIP into one folder. Do not launch from inside the compressed ZIP.
2. Double-click **START_Windows.bat**. This launcher specifically requires 64-bit Python 3.12 with tkinter and creates a separate .venv312 environment, never using the default Python 3.15 or old .venv. It asks permission before installing dependencies, and if Python 3.12 is absent, offers installation using the official Python Install Manager when available. If the manager is unavailable, run py install 3.12 manually or install 64-bit Python 3.12 from python.org. SETUP_Windows.bat performs the same setup without launching detection. Internet access is only needed for installation. All model weights remain included.
3. Wait until the top of the application says **BUILT-IN TRAINED MODEL**. You do not need to click Custom model or run the training workbench.
4. Click **Try included photo** to scan a real multi-part example without the camera. Or choose **Open photo & detect** to load an image of your own.

## 2. Connect the XIAO ESP32-S3 Sense
If you have already uploaded the firmware that supports GETCTRL and SET camera commands, keep it; the included firmware is identical to that release. Otherwise:
- Open `firmware/EPS_XIAO_Camera/EPS_XIAO_Camera.ino` in Arduino IDE.
- Install the Espressif Arduino ESP32 board package using the supported university process. Select Seeed XIAO ESP32S3; select your port, enable **USB CDC On Boot**, and **OPI PSRAM** (menu names depend on board core). Verify and upload. Keep the same board and settings that worked previously.
- Close Arduino Serial Monitor and any other camera/serial app. Launch V8, choose the XIAO COM port and click **Connect USB**.
- Click **Start preview**. Preview is a series of USB snapshots (approximately every 1.6 s when available; actual transfer time varies). It does not run the recognition model continuously.
- **Camera controls** lets you tune brightness, contrast, saturation, sharpness, auto/manual exposure, gain, white balance and white balance mode live, as supported by the actual sensor.

If you see `ready=0 pid=0x0000 psram=0`, verify OPI PSRAM and board selection, disconnect power and reseat the camera module/ribbon as applicable, re-upload and reset. If preview is blurred, correct the physical camera orientation, focus and distance before tuning digital parameters. Do not expect filters to recover missing detail.

## 3. Detect in one of three modes

**Direct photo (no baseline)** — default. Click **Capture & DETECT** to freeze a photo and run two neural models: a location proposer and a separate trained crop classifier. Large photos are also scanned in overlapping tiles. Green means the models agree and the crop gate passed; amber is unconfirmed. Use this for arbitrary online breadboard photographs or a populated board with no empty baseline. The location proposer was trained on component photos, not specifically on your breadboard, and can miss small, occluded or unusual parts.

**Fixed board (recommended for controlled mounting)** — use a firmly mounted overhead camera, an unpowered, empty breadboard and stable diffuse light. Set the camera parameters, click **1 Capture empty baseline** (automatically switches to fixed mode), and optionally drag a scan area around the board. Insert components without moving the board or camera. Click **2 Capture & DETECT**. Frame registration, robust colour differencing and body-focused change segmentation propose regions for the neural classifier. No additional training is required. Sensor adjustments invalidate the old baseline; recapture it after changing settings. Unstable illumination or board motion can cause rejection. To try with images instead, use **Open empty baseline** followed by **Open photo & detect** with a matching before/after photograph.

**Single part (tight close-up)** — use a tightly framed individual component or set the scan area around one body, then **Detect current photo**. Helpful for determining whether a failure involves the scene localiser or the classifier. It is not a multi-component detector.

Click any box/row to see the proposed class, crop and model score. The score is not a calibrated probability of correctness; it is not a measured accuracy percentage. Uncertain matches remain amber. The app reports component families, not measured component values or verified pin connections. It does not reconstruct electrical schematics.

## 4. Camera tuning starting point
- Use diffuse light from two sides rather than a flash or a point light.
- Fill most of the frame with the breadboard; avoid reflections and ensure bands/markings are in focus. Fix the camera before scanning.
- Start with brightness, contrast, saturation and sharpness at zero. Keep auto exposure, auto gain and auto white balance enabled while positioning. If the image is noisy, increase diffuse light before raising gain.
- Change one setting at a time while looking at a neutral white/grey area and actual resistor colour bands. Avoid clipping highlights and shadows. After automatic settings settle, manual locking may improve baseline repeatability if supported by the sensor.
- Adjusting any sensor control invalidates the baseline, even if the picture looks similar. There is intentionally no colour-only classification rule.

## 5. What's in the trained library?
- Frozen quantized DINOv2-small vision encoder, supervised 22-way classification head (21 component families plus Other), and 1,562 reference vectors.
- Archived research counts: 7,777 original training samples/crops, 10,607 views including augmentations. These are not distinct physical specimens.
- Separate CircuitCoach ONNX localiser for direct photo proposals; V8 demands agreement with crop classification.
- Included families: resistors, LEDs, diodes, ceramic/film/electrolytic capacitors, inductors, TO-92 and TO-220 packages, DIP ICs, photoresistors, thermistors, push buttons, potentiometers, buzzers, IC sockets, pin headers, bridge rectifiers, fuses, seven-segment displays, rocker switches. A TO-220 package is not proof that a part is a MOSFET or regulator. SMD parts, exact values and many uncommon components are unsupported.
- The 190 photographed reference images across six contact sheets cover different packages, colours and selected angles. Select **Reference atlas** to view them. `research/` includes physical package research, source URLs, attribution, exact training manifest, archived per-crop predictions and reports. Full source datasets are not redistributed; their images are not required to run the app.

## 6. Evidence, limitations and test plan
The archived V5 held-out **crop** evaluation was 1,400/1,437 correct top-1 (97.4%). 896/905 accepted supported labels correct (99.0% accepted precision), 896/947 supported crops correctly accepted (94.6% recall). Those metrics do NOT describe this new V8 full-board pipeline; thresholds and multi-view checks differ, and some source/specimen overlaps could remain. Archived 36 multi-item bright-background scenes: 87/102 correctly identified (manual matching, not standard mAP). External inductor development check: only 2/6 correct. Inductors are still a particularly weak family.

In the V8 software check the bundled weights correctly classified all six included single-part examples and accepted no objects on a plain blank image. Two included multi-object scene replays produced four and seven accepted labels respectively; they are development smoke tests, not independent detection accuracy. A newly constructed synthetic grid with three archived photographic cutouts located the components but did not confidently classify all of them; this illustrates the localisation/background problem and the need for real-camera testing (raw report in tests/). The 14 inherited software unit tests passed. Linux native CPU runtime was used for neural replay. Windows GUI, firmware compilation/flash, physical XIAO capture and deployment accuracy were not tested here.

For your actual camera, organise an independent benchmark with known parts: start with 10+ distinct physical specimens across priority classes, several orientations, a few empty/negative frames and increasingly dense boards. Do not train or tune to the held-out test. Count wrong labels, misses, false positives and uncertain instances separately. Record precision, recall and time per snapshot. No percent accuracy claim is valid until you measure it on your actual target setup. Schematics are a separate future stage requiring pin/end-point localisation, board calibration and electrical topology.

## 7. Folder map
- START_Windows.bat: main app. START_DETECTION.bat is an identical alias.
- SETUP_Windows.bat: optional explicit dependency installation.
- detection_app.py, neural.py, locator.py, scene.py, detector.py, vision.py: complete desktop recognition pipeline.
- camera.py, camera_controls.py, firmware/: camera capture and live tuning.
- models/: all runtime pretrained weights; no download on startup.
- research/: photo atlases, detailed component research and evaluation archive.
- examples/: included real-photo examples and attribution.
- tests/: automated software and model replay checks.
- TRAIN_OPTIONAL.bat, training_workbench.py, learner.py: optional separate local learning facility; does not replace or automatically modify the built-in neural model. Use only if you deliberately want to save labelled crops. Custom model in detection can load that separately generated local_library; it works in fixed mode only.
- training/: archived research classifier fitting source (requires original saved embedding arrays, not distributed). Training is NOT a startup step.

### Processing and data
The ESP32-S3 captures JPEG images and changes sensor parameters. Neural recognition runs locally on your Windows computer (CPU), not wholly onboard the microcontroller. No Wi-Fi, external recognition service, API key, telemetry or automatic capture storage. Detection keeps images in memory; optional training intentionally writes data to the local library only on explicit save. Package setup is the only step that may download dependencies.

### Attribution
See MODEL_NOTICE.txt, MODEL_LICENSE.txt, MODEL_LICENSE_AGPL-3.0.txt, and the reference/research manifests. Source code is included.
