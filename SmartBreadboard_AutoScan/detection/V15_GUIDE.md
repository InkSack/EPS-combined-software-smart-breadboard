# EPS Smart Breadboard V15 — Numbered grid / geometry registration

**Release scope:** V15 is the first coordinate-registration stage. V14's component recogniser, trained models, reference library, memory, camera settings, mirrored-image correction and USB OV5640 autofocus firmware are retained. V15 adds an independent geometric registration engine. No new neural classifier weights were trained or promoted. Physical camera acquisition still uses the ESP32; all grid fitting is performed on the connected computer, not on the microcontroller.

## 1. Workflow

1. Extract the complete ZIP. Run `START_Windows.bat` for camera and component detection, or `START_GRID.bat` for image-based grid fitting with only four dependencies.
2. In the main detector capture a sharp populated board photograph. Click **V15 Numbered grid**. Alternatively enable **Automatically open numbered grid after board scan** to run automatically after each board snapshot. The same workbench window retains the selected profile, and optional marker/lens calibration while it remains open.
3. Select the correct numbered column count, or click **Suggest profile** to compare 17, 30 and 63 columns. The 400/830 profiles may have differing physical power-rail designs. A custom profile supports 8–100 terminal columns and E–F gap from 1.5–4 pitches. Default E–F separation is three pitches; check the actual board's physical layout.
4. **Automatic grid fit** reconstructs the complete terminal-strip lattice. Teal circles are image-supported aperture candidates. Orange circles are projected sites with no matched aperture. Blue squares indicate geometrically plausible rail points. These are not pin-occupancy detections.
5. Initial orientation is provisional: the repeated symmetric aperture pattern does not encode which end is numbered 1 or which bank is A. Use Reverse numbers / Reverse letters, check against printing at both ends, then Confirm printed numbering. With a completely unlabelled board, define and physically mark your own origin consistently.
6. The alternative **4 named visible holes** allows you to enter four widely separated terminal addresses, then click them on the image. This works when the physical corners are covered, provided sufficient independent evidence remains.
7. Export JSON and PNG. A valid unconfirmed map exports provisional labels only; absolute IDs and template node IDs are null. A failed fit exports no coordinates. Do not use estimated sites to infer occupied holes, electrical continuity, or schematic connectivity.

## 2. Algorithms and research

### Registration
- Multiple morphological closing scales extract local dark aperture-like blobs in low-saturation regions. Shape, size and contrast thresholds limit candidate sizes. V14's existing independent repeated-lattice centres provide corroboration.
- Photometric thresholds, edge contours, quadrilateral hull approximations and observed local lattice directions generate alternative board-outline and grid-seed hypotheses.
- Rectify each candidate quadrilateral using a perspective transform. Search candidate grid pitch and phase with smoothed one-dimensional histogram correlation, including both banks and physical centre spacing. Fit all 10 terminal rows jointly.
- Match candidate points to nearest model sites in pitch units using SciPy cKDTree, with one-to-one assignment. Refine pose with OpenCV RANSAC homography fits, using a tightening distance gate. Local lattice seeding is particularly important when wire loops distort the outer contour.
- Test neighbouring whole-pitch origins to resolve one/two-column shifts that otherwise have deceptively small residuals. Require a wide span of independently supported rows, columns and both banks. Reject off-image projections, insufficient independent support and extra regular rows in a purported centre trench. Printed end labels can resemble aperture extensions; a nearly complete independently supported grid is treated differently from a weak partial grid.
- Project every terminal hole, including unobserved positions, on the accepted plane. This is interpolation/extrapolation of known physical geometry; it is not reconstruction of pixels or inference of obscured pins.
- Power rails use a separate grouped-five pattern search in rectified coordinates. 400 and 830 layouts can propose 25 or 50 points per rail respectively. A pair is exported only when evidence supports both rows and ends; no polarity, rail breaks or continuity is assumed. Some rail layouts will not fit this optional restricted model.
- The grid workbench never passes estimated geometry to the V14 detector suppression mask. Detection and geometry remain independently testable.

### Why this is not neural training
A physical regular grid has an exact structural prior. Training a general component classifier to memorize hole locations is less reliable than projective geometry and independently validated physical coordinates. The new evidence bank is a known-coordinate synthetic stress-test corpus plus real photo replay; it calibrates and tests the geometric algorithm, not the existing component model. V14's 262 curated V14-specific photos and previous trained libraries are retained, with their original provenance, along with model licences.

### Research references (primary sources)
- BusBoard BB170 datasheet, 170 tie-points and 2.54 mm hole pitch: https://www.busboard.com/documents/datasheets/BPS-DAT-%28BB170%29-Datasheet.pdf
- BusBoard BB400 datasheet, 300 central tie-points, four 25-point rails, grid legend and 2.54 mm pitch: https://www.busboard.com/documents/datasheets/BPS-DAT-%28BB400%29-Datasheet.pdf
- BusBoard BB830 datasheet, 630 central tie-points and four 50-point rails: https://www.busboard.com/documents/datasheets/BPS-DAT-%28BB830%29-Datasheet.pdf
- OpenCV homography and RANSAC example: https://docs.opencv.org/4.x/d7/dff/tutorial_feature_homography.html
- OpenCV ArUco board geometry: https://docs.opencv.org/4.11.0/de/d67/group__objdetect__aruco.html
- OpenCV camera calibration: https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html
- Seeed Sense camera documentation including autofocus OV5640 variant: https://wiki.seeedstudio.com/xiao_esp32s3_camera_usage/
- Existing actual image sources: `research/v11_photos/manifest.json`, `research/v11_photos/Chand_CC0_LICENSE.txt`, `research/board_photos/SOURCES.md`. All replay images were already in the V14 package. No external image downloads during recognition.

## 3. Optional calibration — only if needed

### Fixed fiducial tags
- Open `calibration/V15_marker_sheet.png`, print at a size the camera can read, cut around each tag with a white margin. Secure tags 10–13 near distinct corners of the breadboard in the SAME plane as the actual hole entrances. They must not move relative to the board. Exact tag-to-hole distances are not assumed.
- Capture a sharp picture including the board and tags. Fit the numbered grid, verify orientation and click Confirm printed numbering. Learn mounted tags saves their four-corner coordinates in the board plane. Save the calibration JSON.
- For another image of the same board with the same fixed tags, load the calibration and Fit using tags. At least three known tags spanning both axes are needed. Marker pose is validated against current hole evidence; a marker alone is not trusted. Moving tags, changing boards, or changing lens correction requires recalibration.
- Marker-based registration can resolve orientation without repeated manual confirmation. The tag mount itself has not been physically tested here. Do not print markers on top of a powered circuit or obstruct components.

### Lens calibration
- For fisheye/barrel distortion or systematic far-edge errors, print `calibration/V15_checkerboard.png` flat. It has 9×6 inner corners. Measure actual square size in mm.
- Take at least 10–20 sharp checkerboard images at different orientations and positions, including near the four image edges, with the same orientation, sensor resolution and optical settings as your intended snapshots.
- In the extracted folder run (using the appropriate Python environment):
  ```bat
  .venv312\Scripts\python.exe lens_calibration.py path_to_images --cols 9 --rows 6 --square-mm 20 --out lens.json
  ```
  Substitute the measured square size. In the grid-only environment use `.grid312\Scripts\python.exe`. OpenCV detects corners, estimates camera parameters and rejects calibration RMS above 1.5 px. Load lens calibration in workbench before fitting. Exact input resolution must match; clear lens calibration if incompatible. It changes the workbench pixel frame only, not main component detector geometry; export marks lens correction. Autofocus/lens changes can require revalidation.

## 4. Interpretation and safety barriers

- All labels refer to the oriented source snapshot (or optionally lens-corrected snapshot). They are NOT preview coordinates, physical XYZ, or pin locations.
- Reprojection residual is a fitting measure, not confidence probability or true positional error. A low residual alone cannot prove the selected profile or orientation.
- Printed orientation is not OCR-verified; user confirms once per capture unless valid fixed tags are used. Never assume 180° symmetry has been solved by a high score.
- Cropped, dense, dark, transparent, multi-board, or very blurred images may be rejected or occasionally misregistered. Move the camera overhead, use diffuse illumination and framing, select correct profile and use named anchors/tags. Inspect each map before subsequent pin assignment.
- A raised resistor lead or wire can project onto the wrong hole due to parallax. The later V16/V17 stages must trace to the actual insertion point and carry uncertainty. No automatic schematic or occupied-hole labels are added in V15.
- The existing model and firmware are byte-for-byte V14; Python 3.12 Windows launch, physical ESP32/OV5640 acquisition and neural-runtime inference have not been exercised end-to-end during this turn. GUI import, code compilation and local non-neural tests have been exercised. The environment had previously blocked third-party neural-engine telemetry, so no attempt was made to run new neural inference/training here.

## 5. Evidence and reproducibility

See `research/v15/RESULTS.md` for measured release benchmarks and limitations. The exact test seeds, photo IDs, approximate landmarks, per-scene grid residuals and overlays are included. The synthetic generator is reproducible; no user photographs or data were collected. Run `python -m unittest discover -s tests -p "test*.py" -v` in the installed environment. For the fixed final synthetic test sets, run the two commands listed in RESULTS.md. These results do not constitute a measured accuracy percentage for your ESP32 camera.
