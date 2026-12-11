V16.2 RELEASE — Read [V16_2_START_HERE.txt](V16_2_START_HERE.txt) and [V16_2_GUIDE.md](V16_2_GUIDE.md) first. The sections below are archived notes from earlier versions. The new registered pipeline and pin mapper supersede the old whole-board path.

V16.1 RELEASE: Read V16_1_START_HERE.txt and V16_1_GUIDE.md first. The original camera and component-detection setup below remains applicable; the current mapping button is V16.1 Grid & pins.

# EPS Smart Breadboard V16 — Component-to-hole mapping for XIAO ESP32-S3 Sense

**V16 start here:** [V16_START_HERE.txt](V16_START_HERE.txt) and [V16_GUIDE.md](V16_GUIDE.md). This standalone package adds pin-to-hole inference and review after V15 grid registration.

**Previous V15 guide:** [V15_START_HERE.txt](V15_START_HERE.txt) and [V15_GUIDE.md](V15_GUIDE.md). V15 is the complete V14 package plus automatic projective hole registration, numbered grids, estimated/unobserved locations, optional mounted markers and lens calibration. V14 component detection and firmware remain unchanged. The prior sections below document preserved features.

**One standalone package for component detection. The included classifiers are already fitted; there is no required manual training.** The XIAO runs the camera firmware; detailed recognition runs offline on the Windows computer.

## Start here

1. Extract the entire archive to a new directory. Keep the folder structure.
2. Connect the Seeed XIAO ESP32-S3 Sense with the OV5640 autofocus module (MJY50AF F3M V1). Switch off USB power before handling the ribbon. If your V11 protocol-4 firmware is working, **no reflash is needed**. Otherwise, in Arduino IDE, open `firmware/EPS_XIAO_Camera/EPS_XIAO_Camera.ino`. Select **Seeed XIAO ESP32S3**, enable **USB CDC On Boot**, and enable **OPI PSRAM**. Use the Espressif Arduino ESP32 core; the AF library source is included in the sketch folder. Upload the sketch and close Serial Monitor. V11 firmware (protocol 4) adds a responsive AFSTART command and autofocus status queries. Older firmware can still provide compatible snapshot modes but does not implement the new AF behavior.
3. Double-click **START_Windows.bat**. Setup creates a separate 64-bit Python 3.12 environment and installs binary dependencies only after you accept. It does not modify Python 3.15. All models are included. No model downloads.
4. Select the COM port and click **Connect USB**. The preview runs automatically. **Continuous AF**, **5 MP**, **Deep scan + retries**, and **Burst: 3** default to on.
5. Hold the camera and board steady. Click **Capture & Scan**. Allow the progress bar to finish; detailed full-frame scans may take tens of seconds or several minutes depending on the machine, resolution, USB transfer and scene.
6. Inspect the results. Click a row or box to view the crop. Green = model/remembered/user label; amber = uncertain proposal. No result is proof of electrical identity or connection.

## V14 — selective visual comparison, expanded library and board tracing

V14 adds six locally trained visual-cue specialists and an independent diverse prototype bank. Two specialists are enabled after development tests; four are retained for research but deliberately disabled. The original V13.1 pretrained neural ensemble remains the main detector. New photo data: 262 manually reviewed real crops, 233 training / 29 held out by source group. Training views: 2,667 including prior material and simulated/augmented views. No user-side training is required. The full attribution and crop gallery is [research/V14_PHOTO_LIBRARY.html](research/V14_PHOTO_LIBRARY.html). See [research/V14_RESEARCH_AND_RESULTS.md](research/V14_RESEARCH_AND_RESULTS.md) for measured results and scope.

New geometry uses local contrast on dark/large-aperture boards, plus a conservative faint-hole second pass on supported grid locations. The app still calibrates from the captured populated board; no empty frame needed. Strong candidate matches require tight, context and rotated views; if all agree the application skips two redundant transformations while uncertain candidates receive normal extended processing. Saved tags require agreement across views.

**Limitations:** V14 geometry, standalone visual comparison models, and local unit tests were exercised. An environment safeguard stopped a new neural training attempt because the third-party inference runtime attempted telemetry. No new DINOv2 encoder/head was promoted. Full neural detection and physical hardware performance of V14 have not been tested in this environment. No overall accuracy or speed guarantee. Keep the working firmware, use the institution-approved runtime environment and compare a real held-out camera photo.

## V13.1 — camera orientation correction

The **Camera orientation** drop-down now defaults to **Correct mirror (left/right)**. If the image is instead vertically flipped or upside down, select Flip top/bottom or Rotate 180°. The two 90° rotations and As received (no correction) are also available. Use the printed numbering on the breadboard to choose the orientation that matches the real scene.

The chosen orientation is applied once to each decoded USB JPEG, before live display, sharpness scoring, high-resolution capture, detection, and grid mapping. Imported files retain their normal orientation (including existing EXIF handling). The preference is stored locally in camera_orientation.json and reused when the application starts or reconnects. Changing the dropdown clears the previous board/ROI coordinates and optional reference; take a fresh snapshot. Sensor mirror/flip in Camera controls is independent and advanced: avoid enabling both a sensor flip and a redundant software flip.

No ESP32 firmware updates or model retraining are needed. The orientation tests use asymmetric synthetic USB JPEG frames and are not a physical camera test.

## New in V13: trace the breadboard before classifying it

The new **Board geometry** controls are under the camera/scan toolbar.

- **Map board photo**: open an empty or populated photo and trace the visible holes without running the AI model.
- **Use empty reference** (optional): load a clear photo of the same board from the same camera angle, distance and orientation. The reference remains in memory for the session; a populated snapshot can still be scanned without it. If the current grid is geometrically consistent, a few additional individually observed apertures may be corroborated. If geometry is inconsistent, the reference is ignored.
- **Filter board features**: on by default. Uses a repeated two-axis lattice, confirmed dark aperture pixels and narrow paired red/blue rail markings when detectable. Morphological proposals ignore those measured pixels. Boxes overwhelmingly explained by the board are screened, but high-scoring independent neural proposals are preserved for verification. The raw photo is never painted over before neural inference. Toggle off and rescan to compare.
- **Show grid traces**: display cyan observed holes and neighboring visual links, red/blue rail traces, and gold possible centre-gap lines. Hide the overlay to inspect component boxes. These are geometrical links, NOT electrical traces or a schematic.
- **Export map**: explicitly save a PNG overlay and a JSON file with image-coordinate geometry of observed holes and lines. No automatic image saving. Clear reference to remove the session template, and use the existing Clear memory control for user-tag memories.

Automatic tracing runs for every whole-board snapshot. It is not required in Single part mode. If grid confidence is insufficient, the V12 proposal method remains active; a wrong template is not forced on the scene. Severely tilted, dark, very small, or occluded holes can remain unmapped. The overlay only marks visible evidence, not every expected hole.

V13 adds a fitted context-adaptation classifier and background model to the previous pretrained ensemble; the 24 family coverage is unchanged. All default weights ship in this package. The targeted experimental extra head is included for research but deliberately not activated because it did not demonstrate an aggregate improvement. See the measured results and source-photo atlas at `research/V13_RESEARCH_AND_RESULTS.md` and `research/V13_PHOTO_LIBRARY.html`.

## One snapshot, automatic baseline

This release eliminates the empty-board step. A populated snapshot is the only required image, used to derive a local background illumination estimate, identify repeated hole-grid texture and estimate the grid scale. It does **not** subtract the image from itself. Components already on the board are legitimate candidates. When the neural locator identifies a substantial board, V13 scans the padded union of detected board boxes to reduce background clutter. This estimated boundary can miss a partially visible or second board. If no substantial board is identified, grid support and full-frame proposals are used. For a cropped or severely cluttered scene, choose **Set scan area** and rescan; a manual ROI bypasses automatic board-boundary localization; the optional V13 measured structural filter still applies. **Whole frame** clears your ROI and returns to automatic board localization; to force an exact frame/board extent, use **Set scan area**.

The detector performs multiple inference passes:
- Low-compression 2560×1920 snapshot (OV5640); 640×480 USB preview is for framing only, not recognition.
- Burst of 1–5 snapshots, comparing nine original-pixel regions (or nine in your chosen ROI) for sharpness, clipping and exposure and keeping the best. Blur, glare and clipped highlights can still fool a metric.
- Whole-frame neural locator and overlapping native-resolution tiles at two sizes, followed by a selective third smaller-tile pass around unexplained foreground bodies. Every pixel in the chosen region is covered; small board components no longer need to survive resizing the entire image to 640×640. A strong nonzero grid angle triggers an additional straightened-image pass.
- Independent learned patch-token foreground/geometry head adds component-body proposals on overlapping native-resolution tiles; a grid-supported mask removes only small repeated neutral hole candidates.
- Multi-channel local contrast, colour and body-region candidates. Two screening crops, then three additional views for plausible regions (rotation, contrast, 180-degree rotation). Learned family head, older adaptation head, independent shape/colour descriptor classifier, nearest reference-bank comparison and objectness head. Agreement required; no winner selected from an optimistic single view.
- Conditional diode/fuse/resistor/inductor/thermistor and LED/capacitor/photoresistor specialists reallocate evidence only when multiple competing classes are in the same lookalike group.
- With deep scan enabled, uncertain plausible bodies get up to two extra crop/context/rotation/contrast/sharpness rounds (three views per round). The mean of all views, objectness, margin and vote consensus must pass; an optimistic outlier cannot override disagreement. Some visually ambiguous bodies remain amber.
- Suppression of near-duplicate detections, rejection of likely background and explicit amber review items rather than forcing a label. Dense scenes have a proposal cap (320 detailed, 180 standard) reported in the app; cut down the ROI and rescan if reached.

## Optional correction memory — no training requirement

Click a detected region and choose or type the correct name in the **Correct or identify a part** box. If the component was missed entirely, click **Tag missed part**, drag a tight rectangle around the body and enter the name. Click **Remember label for future scans**. User-confirmed labels update the current result. A custom class is allowed; choose **Ignore / background** for an unwanted false positive. The local memory matches similar visual embeddings in future scans. It does not retrain the global model, infer identity from a single dissimilar photo, or guarantee localization of a missed body. Similar-looking parts may require several corrected examples naturally during use. Conflicting visual memories are not forced into a label.

Only explicitly remembered labels and derived 768-dimensional vectors are saved to the user profile (Windows: `%LOCALAPPDATA%\EPS_Smart_Breadboard\visual_memory_v10.npz`). No raw capture/crop is saved automatically. Ordinary camera photos, baseline estimate, and results stay in RAM. **Clear memory** deletes the file. No Wi-Fi, SD, microphone, cloud AI, or telemetry. Because saved labels/embeddings are a new optional feature, review the project's DMP if adopting it outside your current engineering prototype; don't capture people or personal details.

## Camera calibration

The new firmware leaves the OV5640 continuous-focus command active after focusing rather than pausing it. The host begins continuous autofocus on the first steady scene. After AF is active, it does not stop preview to rerun the full blocking focus command at each movement; it checks the sensor status at capture. Explicit Focus now still runs the full focus cycle. First initialization can take longer than later requests. USB autofocus messages report the sensor state, not a guarantee of sharpness. Use **Focus now** to explicitly trigger AF; disable **Continuous AF** to pause it (V11 firmware). The standalone OV5640 AF module can heat up while continuously streaming or focusing; do not leave it running unattended, avoid touching a hot module, and stop/disconnect USB power between experiments. Seeed documents this thermal limitation. Preview is a series of JPEGs with measured delivered FPS, not a conventional webcam stream; it pauses for focus, a still capture, processing, or sensor changes. Processing deliberately does not interrupt the snapshot with preview.

In **Camera controls**:
- Appearance: brightness, contrast, saturation, sensor sharpness.
- White balance: auto, gain and mode.
- Exposure and gain: automatic controls, compensation, manual exposure/gain.
- Optics & JPEG: lens correction, gamma correction, black/white pixel correction, denoise, horizontal mirror and vertical flip; separate snapshot and preview JPEG settings (5–30, lower is higher quality). Availability depends on sensor and Arduino driver. Rejected controls are reported.
- Balanced/glare/dim-light presets apply a set of sensor settings. Changes are live and read back. Settings are not permanently written to flash.

Recommended physical conditions: fixed camera as close as possible while maintaining focus and the entire desired board in frame; even diffuse lighting, avoid direct reflections; board parallel to sensor; clean background, unobstructed lens. Ensure a resistor body is clearly resolved at native image scale, not just recognizable at preview scale. If the board has hundreds of parts or holes are very small, use a smaller scan area or separate closer photographs.

## Recognition coverage and evidence

V13 retains the prior V12 weights, including `models/ensemble_v12.npz` (trained global and lookalike classifier heads, additional real-photo and simulated feature bank) and `models/patch_locator_v12.npz` (trained body foreground and geometry heads). Model inference uses the included frozen DINOv2 encoder and original YOLO locator; neither full backbone was retrained. No manual training is required. See `research/V12_RESEARCH_AND_RESULTS.md` for measured results, data limitations and provenance. The adjustable **Match floor** is 55% by default; it is a model match score, not the probability of correctness. Higher floors reject more. Some ambiguous parts may need a second close-up photo or confirmation.

24 visual families include resistors, diodes, LEDs, three capacitor types, inductors, fuses, TO-92 and TO-220 packages, DIP ICs, push buttons, potentiometers, photoresistors, thermistors, buzzers, pin headers, sockets, bridge rectifiers, rocker switches, 7-segment displays, crystal/resonators, DIP switches and resistor networks. The latter two can be confused with other similar packages. Other/background remains a separate reject class. Wires, electrical values, exact part numbers, polarity and connectivity are not verified. Some components can be missed, especially if occluded or too small. Host-side software and image replays are tested, but the unchanged protocol-4 firmware is not physically tested on your module.

## Troubleshooting

- `ready=0`, `pid=0x0000`, `psram=0`: check camera ribbon with USB disconnected, XIAO board selection, OPI PSRAM and USB CDC. Reflash V11.
- `5MP_requires_OV5640` or stale-resolution errors: check hardware and firmware; temporarily untick 5 MP, reconnect, and try standard snapshot. V11 requires OV5640 for QSXGA.
- Focus error or persistent blur: check lens clearance, lighting and distance, verify OV5640 autofocus version, set **Focus now**. No force on motorized lens.
- Preview still laggy: check measured delivered FPS, USB data cable, light/exposure, and that autofocus or capture isn't in progress. Lower preview quality via a higher JPEG number; do not lower snapshot quality unless transfer fails.
- False/missed detections: first inspect crop quality; use detailed mode, set tighter ROI, straighten extreme views, or optionally tag examples; do not confuse a model score with measured accuracy.
- Dependency issue: run START_Windows again; rename only this folder's broken `.venv312` directory if instructed. Do not select Python 3.15.

## Source and licensing

- Seeed camera and OV5640: https://wiki.seeedstudio.com/xiao_esp32s3_camera_usage/
- Eric Nam autofocus: https://github.com/0015/ESP32-OV5640-AF
- Espressif camera sensor interface: https://github.com/espressif/esp32-camera
- Slicing Aided Hyper Inference (small-object tiling methodology): https://arxiv.org/abs/2202.06934
- Research photos and licenses: `research/board_photos/SOURCES.md`, `research/atlas_photo_manifest.json`, `MODEL_NOTICE.txt`, `MODEL_LICENSE.txt` and `MODEL_LICENSE_AGPL-3.0.txt`.
- `training/train_camera_adapter.py` is the offline research fitting script, not something the group needs to run. Prior research source is retained for traceability.

- Chand public electronic-parts photograph dataset: https://github.com/praneelchand10/Electronics-Parts-Dataset ; associated paper https://doi.org/10.3390/data8010020.
- V11 curated Commons photos and labels: `research/v11_photos/manifest.json`.
